"""Evaluate the deployed PointNet ONNX ellipse models on labeled INI30 samples."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.windows_onnx_predictor import WindowsOnnxEllipsePredictor


def _ellipse_masks(parameters, size=512):
    coordinates = np.linspace(0.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    masks = []
    for center_x, center_y, major, minor, angle in parameters:
        cos_angle = math.cos(float(angle))
        sin_angle = math.sin(float(angle))
        dx = xx - center_x
        dy = yy - center_y
        rotated_x = dx * cos_angle + dy * sin_angle
        rotated_y = -dx * sin_angle + dy * cos_angle
        masks.append(
            (rotated_x / max(float(major), 1e-6)) ** 2
            + (rotated_y / max(float(minor), 1e-6)) ** 2
            <= 1.0
        )
    return masks


def _summarize(predictions, labels):
    center_error = np.linalg.norm(
        (predictions[:, :2] - labels[:, :2]) * 512.0,
        axis=1,
    )
    major_error = np.abs(predictions[:, 2] - labels[:, 2]) * 512.0
    minor_error = np.abs(predictions[:, 3] - labels[:, 3]) * 512.0
    angle_error = np.abs(predictions[:, 4] - labels[:, 4]) % math.pi
    angle_error = np.minimum(angle_error, math.pi - angle_error)
    pred_masks = _ellipse_masks(predictions)
    label_masks = _ellipse_masks(labels)
    ious = []
    for prediction, target in zip(pred_masks, label_masks):
        intersection = np.logical_and(prediction, target).sum()
        union = np.logical_or(prediction, target).sum()
        ious.append(float(intersection / union) if union else 0.0)
    ious = np.asarray(ious)
    return {
        "samples": int(len(labels)),
        "mean_iou": float(ious.mean()),
        "median_iou": float(np.median(ious)),
        "center_error_mean_px": float(center_error.mean()),
        "center_error_median_px": float(np.median(center_error)),
        "p3": float(np.mean(center_error < 3.0)),
        "p5": float(np.mean(center_error < 5.0)),
        "p10": float(np.mean(center_error < 10.0)),
        "p15": float(np.mean(center_error < 15.0)),
        "major_error_mean_px": float(major_error.mean()),
        "minor_error_mean_px": float(minor_error.mean()),
        "angle_error_mean_deg": float(np.degrees(angle_error).mean()),
        "predicted_major_mean_px": float((predictions[:, 2] * 512.0).mean()),
        "predicted_minor_mean_px": float((predictions[:, 3] * 512.0).mean()),
        "target_major_mean_px": float((labels[:, 2] * 512.0).mean()),
        "target_minor_mean_px": float((labels[:, 3] * 512.0).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
    parser.add_argument("--custom-op-library", default="")
    parser.add_argument("--output")
    args = parser.parse_args()

    dataset = np.load(args.samples)
    events = dataset["events"]
    labels = dataset["labels"]
    catalog = json.loads((PROJECT_ROOT / "artifacts/pointnet_models.json").read_text(encoding="utf-8"))
    specifications = {m["id"]: PROJECT_ROOT / m["path"] for m in catalog["models"]}
    result = {
        "dataset": {
            "samples": int(len(events)),
            "total_annotations": int(dataset["total_annotations"]) if "total_annotations" in dataset else len(events),
            "skipped_too_few": int(dataset["skipped_too_few"]) if "skipped_too_few" in dataset else 0,
        }
    }
    for name, model in specifications.items():
        predictor = WindowsOnnxEllipsePredictor(
            model,
            seed=7,
        )
        predictions = np.asarray(
            [predictor.predict(sample) for sample in events],
            dtype=np.float32,
        )
        result[name] = _summarize(predictions, labels)
        print(name, result[name], flush=True)
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
