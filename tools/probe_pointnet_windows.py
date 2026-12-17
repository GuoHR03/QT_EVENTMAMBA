"""Check Windows ONNX CUDA deployments against saved PyTorch real-event references."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.pointnet_predictors import PointNetOnnxEllipsePredictor
from backend.ellipse_decoder import decode_ellipse_vsa


def main():
    os.environ["UI_EVENT_PERFORMANCE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/pointnet_windows_validation.json")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1:
        parser.error("--warmups must be non-negative and --repeats must be positive")
    catalog = json.loads((ROOT / "artifacts/pointnet_models.json").read_text(encoding="utf-8"))
    report = {}
    for model in catalog["models"]:
        predictor = PointNetOnnxEllipsePredictor(ROOT / model["path"])
        with np.load(ROOT / "artifacts" / (model["id"] + "_reference.npz")) as archive:
            reference = {name: archive[name] for name in archive.files}
        errors, decoded_errors, geometry_errors, angle_errors = [], [], [], []
        for slot in range(5):
            feeds = {"events": np.ascontiguousarray(reference[f"events{slot}"].T[None])}
            if predictor.metadata["sampling"] == "pointnet-fps":
                feeds.update({f"fps{stage}": reference[f"fps{slot}_{stage}"] for stage in range(3)})
            actual = predictor.session.run(None, feeds)[0]
            np.testing.assert_allclose(actual, reference[f"raw{slot}"], rtol=1e-3, atol=1e-3)
            errors.append(float(np.max(np.abs(actual-reference[f"raw{slot}"]))))
            decoded = actual
            if predictor.metadata["output"] == "vsa":
                config = predictor.metadata["encoding"]
                decoded = decode_ellipse_vsa(actual, config["matrix"], mode=config["mode"], bessel_scale=config["bessel_scale"])
            # < 0.3 pixel coordinate/axis error on the canonical 512 canvas;
            # angle differences remain below 0.3 degrees for these references.
            np.testing.assert_allclose(decoded[:, :4], reference[f"decoded{slot}"][:, :4], rtol=0, atol=5e-4)
            angle_difference = (decoded[:, 4]-reference[f"decoded{slot}"][:, 4]+np.pi/2)%np.pi-np.pi/2
            np.testing.assert_allclose(angle_difference, 0, rtol=0, atol=.005)
            geometry_errors.append(float(np.max(np.abs(decoded[:, :4]-reference[f"decoded{slot}"][:, :4]))))
            angle_errors.append(float(np.max(np.abs(angle_difference))))
            decoded_errors.append(float(np.max(np.abs(decoded-reference[f"decoded{slot}"]))))
        durations = []
        stage_durations = {name: [] for name in ("sampling", "model", "decode")}
        for slot in range(args.warmups):
            predictor.predict(reference[f"events{slot % 5}"])
        for slot in range(args.repeats):
            started = time.perf_counter()
            predictor.predict(reference[f"events{slot % 5}"])
            durations.append((time.perf_counter()-started)*1000)
            for name, samples in stage_durations.items():
                samples.append(predictor.last_stage_ms[name])
        report[model["id"]] = {"provider": predictor.session.get_providers()[0], "raw_max_abs_error": max(errors), "decoded_max_abs_error": max(decoded_errors), "coordinate_axes_max_abs_error": max(geometry_errors), "angle_max_abs_error_rad": max(angle_errors), "inference_mean_ms": float(np.mean(durations)), "inference_p95_ms": float(np.percentile(durations, 95))}
        report[model["id"]]["stage_ms"] = {
            name: {"mean": float(np.mean(samples)), "p95": float(np.percentile(samples, 95))}
            for name, samples in stage_durations.items()
        }
        report[model["id"]].update({
            "warmups": args.warmups,
            "sample_count": args.repeats,
            "inference_p50_ms": float(np.percentile(durations, 50)),
            "inference_p99_ms": float(np.percentile(durations, 99)),
        })
        print(model["id"], report[model["id"]], flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
