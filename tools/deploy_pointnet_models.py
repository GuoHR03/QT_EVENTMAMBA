"""Import selected training assets, strictly load checkpoints, and verify ONNX exports.

Run with a Python environment containing torch, scipy, onnx and onnxruntime.
The source training project is read-only. Deployment ONNX metadata embeds the
exact decoder matrix/configuration, avoiding separately selected matrix files.
"""

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.pointnet_sampling import pointnet_fps_inputs
from backend.pointnet_specs import MODELS, SOURCE_RUNS, SOURCE_MODULES, catalog_entry

METADATA_KEY = "pointnet.deployment"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_assets(source):
    package = ROOT / "backend/models/pointnet"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text('"""Pointnet-eye inference architectures; see docs/pointnet_deployment.md."""\n', encoding="utf-8")
    for name, deployed_name in SOURCE_MODULES.items():
        text = (source / "models" / (name + ".py")).read_text(encoding="utf-8")
        text = text.replace("from models.", "from backend.models.pointnet.")
        for source_name, deployed_module in sorted(SOURCE_MODULES.items(), key=lambda pair: -len(pair[0])):
            text = text.replace("backend.models.pointnet." + source_name + " import", "backend.models.pointnet." + deployed_module + " import")
        # Remove standalone-script fallback imports inside the package.
        import re
        text = re.sub(r"try:\n    (from backend\.models\.pointnet\.[^\n]+)\nexcept ImportError:\n    from [^\n]+\n", r"\1\n", text)
        text = re.sub(r"try:\n(    from backend\.models\.pointnet\.[\s\S]*?\n    \))\nexcept ImportError:\n    from [\s\S]*?\n    \)\n", lambda match: "\n".join(line[4:] for line in match.group(1).splitlines()) + "\n", text)
        # Functional masks export without CUDA ScatterND duplicate-index warnings.
        if name == "pointnet2_utils":
            text = text.replace("group_idx[sqrdists > radius ** 2] = N", "group_idx = torch.where(sqrdists > radius ** 2, N, group_idx)")
            text = text.replace("group_idx[mask] = group_first[mask]", "group_idx = torch.where(mask, group_first, group_idx)")
        (package / (deployed_name + ".py")).write_text(text, encoding="utf-8")
    shutil.copy2(source / "vsa.py", package / "training_vsa.py")
    for name in MODELS:
        src = source / "checkpoint" / SOURCE_RUNS[name]
        dest = ROOT / "checkpoint" / name
        dest.mkdir(parents=True, exist_ok=True)
        for file in src.iterdir():
            if file.name in ("args.json", "IOUbest_checkpoint.pth", "matrix_A.pt") or file.name.startswith("train_"):
                deployed_file = name + ".pth" if file.name == "IOUbest_checkpoint.pth" else "train_" + name + ".py" if file.name.startswith("train_") else file.name
                shutil.copy2(file, dest / deployed_file)


@contextmanager
def external_sampling(indices):
    originals = []
    def sample(xyz, count):
        return indices[(512, 256, 128).index(count)]
    for name, module in list(sys.modules.items()):
        if name.startswith("backend.models.pointnet.") and hasattr(module, "farthest_point_sample"):
            originals.append((module, module.farthest_point_sample))
            module.farthest_point_sample = sample
    try:
        yield
    finally:
        for module, original in originals:
            module.farthest_point_sample = original


class ExportModel(torch.nn.Module):
    def __init__(self, model, sampled):
        super().__init__()
        self.model = model
        self.sampled = sampled

    def forward(self, events, *indices):
        if self.sampled:
            with external_sampling(indices):
                return self.model(events)[0]
        return self.model(events)[0]


def deploy(source):
    import_assets(source)
    torch.set_num_threads(1)
    reports, catalog = {}, []
    events = np.random.default_rng(2026).uniform(0, 1, (1024, 3)).astype(np.float32)
    events[:, 0] = np.sort(events[:, 0]) * np.float32(0.1)
    tensor = torch.from_numpy(events.T[None])
    for name, (module_name, class_name, label, sampled) in MODELS.items():
        checkpoint_dir = ROOT / "checkpoint" / name
        args = json.loads((checkpoint_dir / "args.json").read_text(encoding="utf-8"))
        if args["model"] != class_name or args["num_point"] != 1024 or args["dataset_time_scale"] != 0.1:
            raise ValueError(f"Unexpected training contract for {name}")
        model = getattr(importlib.import_module("backend.models.pointnet." + module_name), class_name)().eval()
        weights = checkpoint_dir / (name + ".pth")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        metadata = {
            "schema_version": 1, "model_id": name, "label": name, "description": label, "mode": "ellipse",
            "source_run": SOURCE_RUNS[name], "source_checkpoint": "IOUbest_checkpoint.pth",
            "architecture": class_name, "checkpoint": weights.name,
            "checkpoint_sha256": sha256(weights), "training_args_sha256": sha256(checkpoint_dir / "args.json"),
            "input": {"shape": [1, 3, 1024], "channels": ["t", "x", "y"], "time_scale": 0.1, "spatial": "normalized"},
            "sampling": "pointnet-fps" if sampled else "none",
            "output": "direct" if "direct" in name else "vsa",
        }
        encoding = args.get("encoding")
        if encoding:
            matrix_file = checkpoint_dir / "matrix_A.pt"
            matrix = torch.load(matrix_file, map_location="cpu", weights_only=True).float()
            if matrix.shape != (2, 512) or not torch.isfinite(matrix).all():
                raise ValueError(f"Invalid matrix for {name}")
            metadata["encoding"] = {"mode": encoding["mode"], "bessel_scale": encoding["bessel_scale"], "matrix": matrix.tolist(), "matrix_sha256": sha256(matrix_file)}
        torch.manual_seed(7)
        with torch.inference_mode():
            original_output = model(tensor)[0].numpy()
        # Reproduce the three randint starts used by the unmodified training FPS.
        torch.manual_seed(7)
        starts = [int(torch.randint(0, n, (1,))) for n in (1024, 512, 256)]
        fps = pointnet_fps_inputs(events, starts=starts) if sampled else ()
        inputs = (tensor,) + tuple(torch.from_numpy(i) for i in fps)
        wrapper = ExportModel(model, sampled).eval()
        with torch.inference_mode():
            replaced_output = wrapper(*inputs).numpy()
        np.testing.assert_allclose(replaced_output, original_output, rtol=1e-4, atol=2e-5)
        output_path = ROOT / "artifacts" / (name + ".onnx")
        torch.onnx.export(wrapper, inputs, str(output_path), input_names=["events"] + (["fps0", "fps1", "fps2"] if sampled else []), output_names=["prediction"], opset_version=18, dynamo=False)
        graph = onnx.load(str(output_path))
        onnx.helper.set_model_props(graph, {METADATA_KEY: json.dumps(metadata, ensure_ascii=True)})
        onnx.checker.check_model(graph)
        onnx.save(graph, str(output_path))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(output_path), sess_options=options, providers=["CPUExecutionProvider"])
        feeds = {item.name: value.numpy() for item, value in zip(session.get_inputs(), inputs)}
        actual = session.run(None, feeds)[0]
        np.testing.assert_allclose(actual, original_output, rtol=4e-4, atol=5e-5)
        # Additional frames check variable FPS neighborhoods and attention pooling.
        errors = [float(np.max(np.abs(actual - original_output)))]
        for seed in (13, 29):
            sample = np.random.default_rng(seed).uniform(0, 1, (1024, 3)).astype(np.float32)
            sample[:, 0] = np.sort(sample[:, 0]) * np.float32(0.1)
            fps = pointnet_fps_inputs(sample, starts=starts) if sampled else ()
            values = (torch.from_numpy(sample.T[None]),) + tuple(torch.from_numpy(i) for i in fps)
            with torch.inference_mode():
                expected = wrapper(*values).numpy()
            actual = session.run(None, {i.name: v.numpy() for i, v in zip(session.get_inputs(), values)})[0]
            np.testing.assert_allclose(actual, expected, rtol=4e-4, atol=5e-5)
            errors.append(float(np.max(np.abs(actual - expected))))
        reports[name] = {"strict_weights": True, "unmodified_pytorch_fps_match": True, "onnx_max_abs_error": max(errors), "frames": 3, "output_shape": list(actual.shape)}
        catalog.append(catalog_entry(name))
        print(name, reports[name], flush=True)
    (ROOT / "artifacts/pointnet_models.json").write_text(json.dumps({"schema_version": 1, "models": catalog}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / "artifacts/pointnet_export_validation.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    from tools.refresh_asset_manifest import refresh_manifest
    refresh_manifest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    deploy(parser.parse_args().source.resolve())
