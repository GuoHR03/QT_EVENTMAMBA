import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.ellipse_decoder import decode_ellipse_vsa
from backend.pointnet_predictors import PointNetOnnxEllipsePredictor, validate_deployment
from backend.pointnet_sampling import pointnet_fps_inputs
from backend.pointnet_specs import MODELS, catalog_entry
from backend.windows_onnx_predictor import WindowsOnnxPredictorRuntime
from backend.inference_backend_runtime import build_windows_launch
from tools.validate_pointnet_artifacts import validate_pointnet_model

ROOT = Path(__file__).resolve().parents[1]


def test_committed_catalog_matches_pointnet_specs():
    catalog = json.loads((ROOT / "artifacts/pointnet_models.json").read_text(encoding="utf-8"))
    assert catalog["schema_version"] == 1
    assert catalog["models"] == [catalog_entry(name) for name in MODELS]


def test_all_deployed_architectures_have_matching_self_contained_contracts():
    catalog = json.loads((ROOT / "artifacts/pointnet_models.json").read_text(encoding="utf-8"))
    assert len(catalog["models"]) == 6
    for entry in catalog["models"]:
        assert entry["label"] == entry["id"]
        for key in ("path", "script"):
            path = ROOT / entry[key]
            assert path.is_file()
            assert path.stem == entry["id"]
        assert (ROOT / entry["training_script"]).is_file()
        result = validate_pointnet_model(ROOT / entry["path"])
        assert result["model_id"] == entry["id"]
        assert result["output"] in ("vsa", "direct")
        import onnx
        graph = onnx.load(str(ROOT / entry["path"]))
        metadata = json.loads({p.key: p.value for p in graph.metadata_props}["pointnet.deployment"])
        assert metadata["checkpoint"] == Path(entry["weights"]).name
        assert len(metadata["checkpoint_sha256"]) == 64
        int(metadata["checkpoint_sha256"], 16)
        assert metadata["source_run"] == entry["source_run"]


def test_deployed_checkpoint_hashes_when_training_weights_are_available():
    catalog = json.loads((ROOT / "artifacts/pointnet_models.json").read_text(encoding="utf-8"))
    if not all((ROOT / entry["weights"]).is_file() for entry in catalog["models"]):
        pytest.skip("Training checkpoints are optional; release verification requires them separately")
    import onnx
    for entry in catalog["models"]:
        graph = onnx.load(str(ROOT / entry["path"]))
        metadata = json.loads({p.key: p.value for p in graph.metadata_props}["pointnet.deployment"])
        assert metadata["checkpoint_sha256"] == hashlib.sha256((ROOT / entry["weights"]).read_bytes()).hexdigest()


def test_runtime_does_not_load_unselected_center_or_require_its_dll(monkeypatch):
    ellipse = SimpleNamespace(load_message="ellipse", predict=lambda _data: [.5, .5, .1, .05, 0])
    def fail(*_args, **_kwargs):
        raise AssertionError("Unselected center model must not be loaded")
    monkeypatch.setattr("backend.windows_onnx_predictor.WindowsOnnxCenterPredictor", fail)
    monkeypatch.setattr("backend.windows_onnx_predictor.WindowsOnnxEllipsePredictor", lambda *_args: ellipse)
    runtime = WindowsOnnxPredictorRuntime("missing-center", "ellipse", "", "missing-dll", initial_mode="ellipse")
    assert runtime.predictors == {"ellipse": ellipse}
    assert runtime.process_data(np.zeros((1024, 3), np.float32))["values"] == [.5, .5, .1, .05, 0]


def test_pointnet_fps_does_not_sort_intermediate_clouds():
    events = np.random.default_rng(13).random((1024, 3), dtype=np.float32)
    starts = [900, 350, 120]
    stages = pointnet_fps_inputs(events, starts=starts)
    points = events
    for stage, indices in enumerate(stages):
        assert indices[0, 0] == starts[stage]
        assert not np.array_equal(indices[0], np.sort(indices[0]))
        # The second point must maximize distance from this stage's start.
        delta = points-points[starts[stage]]
        assert indices[0, 1] == np.argmax(np.sum(delta*delta, axis=1))
        points = points[indices[0]]


def test_deployment_rejects_unconfigured_or_mismatched_vsa():
    with pytest.raises(ValueError, match="metadata"):
        validate_deployment({})
    metadata = {"schema_version": 1, "mode": "ellipse", "input": {"shape": [1, 3, 1024], "channels": ["t", "x", "y"], "time_scale": .1, "spatial": "normalized"}, "sampling": "none", "output": "vsa", "encoding": {"mode": "complete", "bessel_scale": 4, "matrix": [[1]*512]*2}}
    with pytest.raises(ValueError, match="rank two"):
        validate_deployment(metadata)


def test_windows_launch_rejects_pytorch_instead_of_loading_a_default():
    with pytest.raises(ValueError, match="requires an ONNX"):
        build_windows_launch(str(ROOT), "selected.pth", "ellipse", 5555, "nonce",
                             center_model="center.onnx", ellipse_model="ellipse.onnx",
                             ellipse_matrix="", custom_op_library="scan.dll",
                             python_executable="python.exe", backend_executable="backend.exe", frozen=False)


def test_windows_ellipse_launch_does_not_require_removed_assets():
    launch = build_windows_launch(str(ROOT), "artifacts/pointnet_direct.onnx", "ellipse", 5555, "nonce",
                                 center_model="missing-center.onnx", ellipse_model="missing-ellipse.onnx",
                                 ellipse_matrix="missing-matrix.npy", custom_op_library="missing-scan.dll",
                                 python_executable="python.exe", backend_executable="backend.exe", frozen=False,
                                 is_file=lambda p: p.endswith(("pointnet_direct.onnx", "python.exe", "windows_backend.py")))
    assert launch.active_model_path.endswith("pointnet_direct.onnx")


@pytest.mark.parametrize("mode", ["basic", "complete"])
def test_decoder_recovers_center_using_matrix_inverse(mode):
    matrix = np.random.default_rng(8814).normal(0, .75, (2, 512)).astype(np.float32)
    center = np.array([[.3, .6]], dtype=np.float32)
    phase = center @ matrix
    vector = np.concatenate((np.cos(phase)*.97, np.sin(phase)*.97), axis=1)
    decoded = decode_ellipse_vsa(vector, matrix, mode=mode)
    np.testing.assert_allclose(decoded[:, :2], center, atol=1e-6)
    assert np.isfinite(decoded).all()


@pytest.mark.parametrize("mode", ["bad", None])
def test_decoder_rejects_unknown_encoding(mode):
    with pytest.raises(ValueError, match="mode"):
        decode_ellipse_vsa(np.ones((1, 8)), np.ones((2, 4)), mode=mode)
