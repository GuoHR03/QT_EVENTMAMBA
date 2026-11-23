"""Verify every deployment against its PyTorch checkpoint on real cached events."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.ellipse_decoder import decode_ellipse_vsa
from backend.models.pointnet import training_vsa
from backend.pointnet_predictors import PointNetOnnxEllipsePredictor
from backend.pointnet_sampling import pointnet_fps_inputs
from tools.deploy_pointnet_models import ExportModel, MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", default="artifacts/experimental/id001_h5_exact_eval.npz")
    parser.add_argument("--output", default="artifacts/pointnet_cpu_validation.json")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    dataset = np.load(args.samples)
    events = dataset["events"]
    torch.set_num_threads(1)
    report = {"dataset": str(args.samples), "sample_count": len(events), "models": {}}
    for name, (module, class_name, label, sampled) in MODELS.items():
        path = ROOT / "artifacts" / (name + ".onnx")
        predictor = PointNetOnnxEllipsePredictor(path)
        model = getattr(importlib.import_module("backend.models.pointnet." + module), class_name)().eval()
        model.load_state_dict(torch.load(ROOT / "checkpoint" / name / (name + ".pth"), weights_only=True, map_location="cpu"), strict=True)
        wrapper = ExportModel(model, sampled).eval()
        raw_errors, decoded_errors, saved_reference = [], [], {}
        for index in np.linspace(0, len(events)-1, 5, dtype=int):
            sample = events[index]
            indices = pointnet_fps_inputs(sample, np.random.default_rng(7)) if sampled else ()
            tensors = (torch.from_numpy(np.ascontiguousarray(sample.T[None])),) + tuple(torch.from_numpy(i) for i in indices)
            with torch.inference_mode():
                reference = wrapper(*tensors)
            feeds = {i.name: t.numpy() for i, t in zip(predictor.session.get_inputs(), tensors)}
            actual = predictor.session.run(None, feeds)[0]
            # Real point clouds have nearly tied KNN/ball distances. BLAS
            # rounding can change one neighbor; bound VSA error explicitly.
            np.testing.assert_allclose(actual, reference.numpy(), rtol=1e-3, atol=1e-3)
            raw_errors.append(float(np.max(np.abs(actual-reference.numpy()))))
            slot = len(raw_errors) - 1
            saved_reference[f"events{slot}"] = sample
            saved_reference[f"raw{slot}"] = reference.numpy()
            for stage, indices_array in enumerate(indices):
                saved_reference[f"fps{slot}_{stage}"] = indices_array
            if predictor.metadata["output"] == "vsa":
                config = predictor.metadata["encoding"]
                real, imag = reference.chunk(2, dim=1)
                original_decoded = training_vsa.Decode_VSA(torch.complex(real, imag), torch.tensor(config["matrix"]), mode=config["mode"], bessel_scale=config["bessel_scale"]).numpy()
                decoded = decode_ellipse_vsa(reference.numpy(), config["matrix"], mode=config["mode"], bessel_scale=config["bessel_scale"])
                # Angles are equivalent modulo pi and unstable for near-circles.
                np.testing.assert_allclose(decoded[:, :4], original_decoded[:, :4], rtol=3e-4, atol=3e-5)
                np.testing.assert_allclose(decoded[:, 4], original_decoded[:, 4], rtol=3e-4, atol=3e-5)
                decoded_errors.append(float(np.max(np.abs(decoded-original_decoded))))
                saved_reference[f"decoded{slot}"] = original_decoded
            else:
                saved_reference[f"decoded{slot}"] = reference.numpy()
        np.savez(ROOT / "artifacts" / (name + "_reference.npz"), **saved_reference)
        if args.reference_only:
            print(name, "reference verified", flush=True)
            continue
        started = time.perf_counter()
        predictions = np.asarray([predictor.predict(e) for e in events], dtype=np.float32)
        elapsed = time.perf_counter()-started
        target = dataset["labels"]
        distance = np.linalg.norm((predictions[:, :2]-target[:, :2])*512, axis=1)
        angle = np.abs((predictions[:, 4]-target[:, 4]+np.pi/2)%np.pi-np.pi/2)
        report["models"][name] = {
            "label": name, "provider": predictor.session.get_providers()[0],
            "raw_max_abs_error": max(raw_errors), "decoder_max_abs_error": max(decoded_errors, default=0),
            "mean_inference_ms": elapsed*1000/len(events), "center_error_mean_px": float(distance.mean()),
            "center_p3": float((distance<3).mean()), "center_p10": float((distance<10).mean()),
            "axis_error_mean_px": (np.abs(np.abs(predictions[:, 2:4])-target[:, 2:4])*512).mean(axis=0).tolist(),
            "angle_error_mean_degrees": float(np.rad2deg(angle).mean()),
        }
        print(name, report["models"][name], flush=True)
    if not args.reference_only:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
