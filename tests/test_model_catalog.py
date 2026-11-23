import json
from pathlib import Path

import pytest

from app import model_catalog

from app.model_catalog import deployed_models, model_display_name


def test_model_menu_matches_explorer_filenames_and_order():
    models = deployed_models()
    assert [model["label"] for model in models] == [
        "eventmamba_center.onnx",
        "pointnet_direct.onnx",
        "pointnet_vsa.onnx",
        "pointnet2_ball_vsa.onnx",
        "pointnet2_fused_vsa.onnx",
        "pointnet2_knn_complete.onnx",
        "pointnet2_knn_direct.onnx",
    ]
    for model in models:
        assert model["label"] == Path(model["path"]).name
        assert Path(model["path"]).is_file()


def test_display_keeps_file_extension_for_both_model_formats():
    assert model_display_name(r"E:\models\pointnet_vsa.onnx") == "pointnet_vsa.onnx"
    assert model_display_name("/models/pointnet_vsa.pth") == "pointnet_vsa.pth"


@pytest.fixture
def catalog_root(tmp_path, monkeypatch):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "checkpoint/eventmamba_center").mkdir(parents=True)
    (tmp_path / "artifacts/eventmamba_center.onnx").write_bytes(b"discovery fixture")
    (tmp_path / "checkpoint/eventmamba_center/eventmamba_center.pth").write_bytes(b"discovery fixture")
    monkeypatch.setattr(model_catalog, "project_root", lambda: tmp_path)
    return tmp_path


@pytest.mark.parametrize("runtime, suffix", [("windows", ".onnx"), ("wsl", ".pth")])
def test_missing_catalog_keeps_independently_discovered_center(catalog_root, runtime, suffix):
    messages = []
    models = deployed_models(runtime, on_error=messages.append)
    assert [m["id"] for m in models] == ["eventmamba_center"]
    assert models[0]["label"] == "eventmamba_center" + suffix
    assert messages


@pytest.mark.parametrize("content", [b"{bad json", b"\xff", b"[]", b'{}',
    b'{"schema_version":2,"models":[]}', b'{"schema_version":1,"models":{}}'])
def test_unreadable_or_invalid_catalog_keeps_center(catalog_root, content):
    (catalog_root / "artifacts/pointnet_models.json").write_bytes(content)
    messages = []
    assert [m["id"] for m in deployed_models(on_error=messages.append)] == ["eventmamba_center"]
    assert len(messages) == 1


@pytest.mark.parametrize("bad_entry", [None, {}, {"id": "bad", "mode": "unknown", "path": "artifacts/valid.onnx"},
    {"id": "bad", "mode": "ellipse", "path": None},
    {"id": "bad", "mode": "ellipse", "path": "../escape.onnx"},
    {"id": "bad", "mode": "ellipse", "path": "artifacts/valid.onnx", "description": 1},
    {"id": "bad", "mode": "ellipse", "path": "artifacts/wrong.pth"}])
def test_one_invalid_catalog_item_does_not_hide_valid_neighbors(catalog_root, bad_entry):
    (catalog_root / "artifacts/valid.onnx").write_bytes(b"discovery fixture")
    valid = {"id": "valid", "mode": "ellipse", "path": "artifacts/valid.onnx"}
    (catalog_root / "artifacts/pointnet_models.json").write_text(json.dumps(
        {"schema_version": 1, "models": [bad_entry, valid]}), encoding="utf-8")
    messages = []
    models = deployed_models(on_error=messages.append)
    assert [m["id"] for m in models] == ["eventmamba_center", "valid"]
    assert len(messages) == 1


def test_catalog_duplicates_are_skipped_and_missing_files_are_optional(catalog_root):
    (catalog_root / "artifacts/valid.onnx").write_bytes(b"discovery fixture")
    entries = [{"id": "valid", "mode": "ellipse", "path": "artifacts/valid.onnx"},
               {"id": "valid", "mode": "ellipse", "path": "artifacts/valid.onnx"},
               {"id": "second", "mode": "ellipse", "path": "artifacts/valid.onnx"},
               {"id": "absent", "mode": "ellipse", "path": "artifacts/absent.onnx"}]
    (catalog_root / "artifacts/pointnet_models.json").write_text(json.dumps(
        {"schema_version": 1, "models": entries}), encoding="utf-8")
    messages = []
    assert len(deployed_models(on_error=messages.append)) == 2
    assert len(messages) == 2


def test_catalog_read_error_is_reported_without_breaking_discovery(catalog_root, monkeypatch):
    original = Path.read_text

    def denied(path, *args, **kwargs):
        if path.name == "pointnet_models.json":
            raise PermissionError("catalog unavailable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied)
    messages = []
    assert len(deployed_models(on_error=messages.append)) == 1
    assert "catalog unavailable" in messages[0]


def test_wsl_catalog_contains_both_center_and_ellipse_weights(catalog_root):
    weights = catalog_root / "checkpoint/ellipse.pth"
    weights.write_bytes(b"discovery fixture")
    entry = {"id": "ellipse", "mode": "ellipse", "weights": "checkpoint/ellipse.pth"}
    (catalog_root / "artifacts/pointnet_models.json").write_text(json.dumps(
        {"schema_version": 1, "models": [entry]}), encoding="utf-8")
    models = deployed_models("wsl")
    assert {m["id"] for m in models} == {"eventmamba_center", "ellipse"}
    assert all(Path(m["path"]).suffix == ".pth" for m in models)
