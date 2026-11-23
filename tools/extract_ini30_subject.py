"""Extract model-ready ellipse samples from one INI30 AEDAT4 recording."""

import argparse
import csv
import math
from pathlib import Path

import dv_processing as dv
import numpy as np


def _normalize_angle(angle):
    return (angle + math.pi / 2.0) % math.pi - math.pi / 2.0


def _normalized_label(row):
    center_x = (float(row["center_x"]) - 96.0) / 512.0
    center_y = (float(row["center_y"]) + 16.0) / 512.0
    axis_x = float(row["axis_x"]) / 512.0
    axis_y = float(row["axis_y"]) / 512.0
    angle = math.radians(float(row["angle"]))
    if axis_x >= axis_y:
        major, minor = axis_x, axis_y
    else:
        major, minor = axis_y, axis_x
        angle += math.pi / 2.0
    return np.asarray(
        [center_x, center_y, major, minor, _normalize_angle(angle)],
        dtype=np.float32,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    subject = Path(args.subject)
    annotation_path = subject / "annotations.csv"
    event_path = subject / "events.aedat4"
    with annotation_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if str(row.get("possible", "visible")).strip().lower()
            in {"", "visible", "true", "1", "yes"}
        ]
    rows.sort(key=lambda row: int(row["timestamp"]))

    recording = dv.io.MonoCameraRecording(str(event_path))
    rng = np.random.default_rng(args.seed)
    samples = []
    labels = []
    timestamps = []
    event_counts = []
    skipped_too_few = 0

    for previous, current in zip(rows, rows[1:]):
        start = int(previous["timestamp"])
        end = int(current["timestamp"])
        events = recording.getEventsTimeRange(start, end).numpy()
        keep = (events["x"] >= 96) & (events["x"] < 608)
        events = events[keep]
        event_counts.append(len(events))
        if len(events) < args.points:
            skipped_too_few += 1
            continue

        x = (events["x"].astype(np.float32) - 96.0) / 512.0
        y = (events["y"].astype(np.float32) + 16.0) / 512.0
        timestamp = events["timestamp"].astype(np.float64)
        time_span = timestamp[-1] - timestamp[0]
        t = ((timestamp - timestamp[0]) / (time_span + 1e-5) * 0.1).astype(
            np.float32
        )

        if len(events) > args.points:
            indices = np.sort(
                rng.choice(len(events), args.points, replace=False)
            )
        else:
            indices = np.arange(args.points)
        samples.append(np.stack((t[indices], x[indices], y[indices]), axis=1))
        labels.append(_normalized_label(current))
        timestamps.append(end)

    if not samples:
        raise RuntimeError("No INI30 intervals contained enough cropped events")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        events=np.asarray(samples, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.float32),
        timestamps=np.asarray(timestamps, dtype=np.int64),
        interval_event_counts=np.asarray(event_counts, dtype=np.int64),
        total_annotations=np.asarray(len(rows), dtype=np.int64),
        skipped_too_few=np.asarray(skipped_too_few, dtype=np.int64),
    )
    print(
        f"saved={output} samples={len(samples)} annotations={len(rows)} "
        f"skipped_too_few={skipped_too_few}"
    )


if __name__ == "__main__":
    main()
