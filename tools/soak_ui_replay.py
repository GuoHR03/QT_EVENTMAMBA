"""Exercise Qt file replay with simulated or real predictions and process resource tracking."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _release_test_log(path):
    # The Windows launcher can exit just before its child releases stdout.
    # Retry only sharing violations on our own temporary log.
    for attempt in range(21):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) != 32 or attempt == 20:
                raise
            time.sleep(0.05)


class ReplayProgress:
    """Require new output on each complete replay, even if the backend stays alive."""

    def __init__(self, started, real, timeout_s):
        self.timeout_s = timeout_s
        keys = ("frames", "predictions", "overlays") if real else ("frames",)
        self.last = dict.fromkeys(keys, started)
        self.counts = dict.fromkeys(keys, 0)
        self.baseline = self.counts.copy()

    def check(self, now, stats, completed=False):
        for key, count in self.counts.items():
            if stats[key] > count:
                self.last[key] = now
                self.counts[key] = stats[key]
            if now - self.last[key] >= self.timeout_s:
                raise RuntimeError(f"No new {key} for {self.timeout_s:g} s")
            if completed and stats[key] == self.baseline[key]:
                raise RuntimeError(f"Replay completed without new {key}")
        if completed:
            self.baseline = self.counts.copy()


def run(duration_s, input_path=None, real_inference=False, stall_s=5.0):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from app.bootstrap import configure_runtime
    configure_runtime(str(ROOT / "main.py"))
    import h5py
    import numpy as np
    from PyQt6.QtCore import QEventLoop, QSettings, QTimer
    from PyQt6.QtWidgets import QApplication
    from app.preferences import PreferenceStore
    from app.widget import MainWindow
    from backend.event_processing import EVENT_CD_DTYPE
    from tools.smoke_ui_window import close_selection_window
    from tools.process_metrics import ProcessResourceSampler

    resources = ProcessResourceSampler()

    application = QApplication.instance() or QApplication([])
    application.setQuitOnLastWindowClosed(False)
    loop = QEventLoop()
    failures = []
    previous_hook = sys.excepthook
    def fail(kind, value, tb):
        failures.append("".join(traceback.format_exception(kind, value, tb)))
        print(failures[-1], file=sys.stderr, flush=True)
        loop.quit()
    sys.excepthook = fail
    window = None
    timers = []
    tracemalloc.start()
    try:
        with tempfile.TemporaryDirectory(prefix="ui-replay-soak-") as directory, ExitStack() as cleanup:
            cleanup.enter_context(patch.dict(os.environ, UI_EVENT_PERFORMANCE="1"))
            path = Path(input_path).resolve() if input_path else Path(directory) / "events.h5"
            if input_path:
                if not path.is_file():
                    raise ValueError(f"Input file does not exist: {path}")
            else:
                # The center model needs at least 1024 events per 20 ms window.
                step_us = 10 if real_inference else 100
                events = np.zeros(10000000 // step_us, dtype=EVENT_CD_DTYPE)
                events["t"] = np.arange(len(events)) * step_us
                events["x"] = np.arange(len(events)) % 320
                events["y"] = np.arange(len(events)) % 240
                events["p"] = np.arange(len(events)) % 2
                with h5py.File(path, "w") as handle:
                    handle.attrs["width"], handle.attrs["height"] = 320, 240
                    handle.create_dataset("events", data=events)
            settings = QSettings(str(Path(directory) / "preferences.ini"), QSettings.Format.IniFormat)
            # Keep the test backend from truncating the desktop session's log.
            if real_inference:
                cleanup.callback(_release_test_log, Path(directory) / "eventmamba_backend.log")
                with patch.dict(os.environ, UI_EVENT_LOG_DIR=directory):
                    window = MainWindow(preference_store=PreferenceStore(settings))
            else:
                window = MainWindow(preference_store=PreferenceStore(settings))
            cleanup.callback(lambda: close_selection_window(window) if not window.shutdown.ready else None)
            window.controller.set_input_file(str(path))
            window.view_state.set_input_file(str(path))
            if real_inference:
                import socket
                from backend.settings import DEFAULT_CENTER_ONNX_MODEL
                if window.controller.inference_runtime_kind != "windows":
                    raise RuntimeError("Real replay requires the Windows ONNX runtime")
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    port = listener.getsockname()[1]
                model = str(ROOT / DEFAULT_CENTER_ONNX_MODEL)
                window.controller.set_weights_path(model)
                window.controller.backend.start_eventmamba_backend(model, port=port)
                window.controller.backend.start_eventmamba_network(port=port)
            window.show()
            stats = {"frames": 0, "replay_starts": 0, "max_prediction_buffer": 0}
            memory = []
            started = time.monotonic()

            stats.update(predictions=0, overlays=0, peak_overlay_p95_ms=0.0, providers={})
            progress = ReplayProgress(started, real_inference, stall_s)
            previous_frame = None
            frame_gaps = []

            def prediction_received(result, timestamp):
                if isinstance(result, dict) and result.get("msg_type") == "PREDICTION":
                    stats["predictions"] += 1
                    if real_inference:
                        provider = result.get("execution", {}).get("provider", "unknown")
                        counts = stats["providers"]
                        counts[provider] = counts.get(provider, 0) + 1
                    stats["max_prediction_buffer"] = max(stats["max_prediction_buffer"], len(window.predictions.buffer))

            def frame_received(image, timestamp):
                nonlocal previous_frame
                now = time.perf_counter()
                if previous_frame is not None:
                    frame_gaps.append((now - previous_frame) * 1000)
                previous_frame = now
                stats["frames"] += 1
                if real_inference:
                    return
                window.controller.backend.prediction_signal.emit(
                    {"msg_type": "PREDICTION", "values": [0.5, 0.5], "prediction_mode": "center"},
                    timestamp,
                )

            def sample_overlay():
                snapshot = window.performance_metrics.snapshot()
                stats["overlays"] = window.performance_metrics.overlay_total
                stats["peak_overlay_p95_ms"] = max(stats["peak_overlay_p95_ms"], snapshot.overlay_p95_ms)
                return {
                    "display": snapshot.display_p95_ms,
                    "window_wait": snapshot.window_wait_p95_ms,
                    "payload": snapshot.payload_build_p95_ms,
                    "queue": snapshot.queue_wait_p95_ms,
                    "zmq": snapshot.zmq_p95_ms,
                    "inference": snapshot.inference_p95_ms,
                    "first_overlay": snapshot.overlay_p95_ms,
                }

            def poll():
                nonlocal previous_frame
                latency = sample_overlay()
                if real_inference and not window.controller.is_inference_running():
                    raise RuntimeError("Inference stopped during replay")
                if window.controller.camera_state == "failed":
                    raise RuntimeError("Replay failed during soak")
                stopped = not window.controller.is_camera_running()
                progress.check(time.monotonic(), stats, completed=stopped and stats["replay_starts"] > 0)
                if stopped:
                    previous_frame = None
                    stats["replay_starts"] += 1
                    window.toggle_camera()
                memory.append(dict(resources.sample(), elapsed_s=time.monotonic() - started,
                                   p95_ms=latency,
                                   python_bytes=tracemalloc.get_traced_memory()[0]))

            window.controller.backend.image_signal.connect(frame_received)
            window.controller.backend.prediction_signal.connect(prediction_received)
            poll_timer, stop_timer = QTimer(), QTimer()
            timers.extend([poll_timer, stop_timer])
            poll_timer.timeout.connect(poll)
            stop_timer.setSingleShot(True)
            stop_timer.timeout.connect(loop.quit)
            poll_timer.start(1000)
            stop_timer.start(int(duration_s * 1000))
            QTimer.singleShot(0, poll)
            loop.exec()
            for timer in timers:
                timer.stop()
            latency = sample_overlay()
            progress.check(time.monotonic(), stats)
            close_selection_window(window)
            if failures:
                raise RuntimeError("\n".join(failures))
            if real_inference and not stats["overlays"]:
                raise RuntimeError(f"No timed prediction reached the viewport: {stats}")
            if stats["frames"] < 1 or stats["max_prediction_buffer"] > window.predictions.max_predictions:
                raise RuntimeError(f"Replay/buffer invariant failed: {stats}")
            if frame_gaps and sum(frame_gaps) > 0:
                stats.update(
                    active_fps=1000.0 * len(frame_gaps) / sum(frame_gaps),
                    frame_gap_p95_ms=float(np.percentile(frame_gaps, 95)),
                    frame_gap_max_ms=max(frame_gaps),
                    frame_gaps_over_50ms=sum(gap > 50 for gap in frame_gaps),
                )
            memory.append(dict(resources.sample(), elapsed_s=time.monotonic() - started,
                               p95_ms=latency,
                               python_bytes=tracemalloc.get_traced_memory()[0]))
            resource_summary = {
                key: {"first": memory[0][key], "last": memory[-1][key],
                      "peak": max(sample[key] for sample in memory)}
                for key in ("python_bytes", "rss_bytes", "private_bytes", "handle_count")
            }
            return dict(stats, duration_s=time.monotonic() - started, memory_samples=memory,
                        resources=resource_summary,
                        input=str(path) if input_path else "synthetic H5",
                        inference="Windows ONNX center" if real_inference else "simulated predictions")
    finally:
        for timer in timers:
            timer.stop()
        sys.excepthook = previous_hook
        tracemalloc.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-inference", action="store_true", help="Launch the Windows ONNX center model")
    parser.add_argument("--duration-s", type=int, default=60)
    parser.add_argument("--stall-s", type=float, default=5.0, help="Maximum time without new output")
    parser.add_argument("--input", type=Path, help="Existing RAW/H5/AEDAT4 file; default generates synthetic H5")
    parser.add_argument("--output", type=Path, default=ROOT / "build/ui_replay_soak.json")
    args = parser.parse_args()
    if args.duration_s < 1:
        parser.error("--duration-s must be positive")
    if not math.isfinite(args.stall_s) or args.stall_s <= 0:
        parser.error("--stall-s must be finite and positive")
    report = run(args.duration_s, args.input, args.real_inference, args.stall_s)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "memory_samples"}), flush=True)


if __name__ == "__main__":
    main()
