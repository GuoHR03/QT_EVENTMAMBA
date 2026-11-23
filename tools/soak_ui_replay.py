"""Run real Qt/H5 replay with simulated predictions and Python memory tracking."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(duration_s):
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

    application = QApplication.instance() or QApplication([])
    application.setQuitOnLastWindowClosed(False)
    loop = QEventLoop()
    failures = []
    previous_hook = sys.excepthook
    def fail(kind, value, tb):
        failures.append("".join(traceback.format_exception(kind, value, tb)))
        loop.quit()
    sys.excepthook = fail
    window = None
    timers = []
    tracemalloc.start()
    try:
        with tempfile.TemporaryDirectory(prefix="ui-replay-soak-") as directory, ExitStack() as cleanup:
            path = Path(directory) / "events.h5"
            events = np.zeros(100000, dtype=EVENT_CD_DTYPE)
            events["t"] = np.arange(len(events)) * 100
            events["x"] = np.arange(len(events)) % 320
            events["y"] = np.arange(len(events)) % 240
            events["p"] = np.arange(len(events)) % 2
            with h5py.File(path, "w") as handle:
                handle.attrs["width"], handle.attrs["height"] = 320, 240
                handle.create_dataset("events", data=events)
            settings = QSettings(str(Path(directory) / "preferences.ini"), QSettings.Format.IniFormat)
            window = MainWindow(preference_store=PreferenceStore(settings))
            cleanup.callback(lambda: close_selection_window(window) if not window.shutdown.ready else None)
            window.controller.set_input_file(str(path))
            window.view_state.set_input_file(str(path))
            window.show()
            stats = {"frames": 0, "replay_starts": 0, "max_prediction_buffer": 0}
            memory = []
            started = time.monotonic()

            def frame_received(image, timestamp):
                stats["frames"] += 1
                window.controller.backend.prediction_signal.emit(
                    {"msg_type": "PREDICTION", "values": [0.5, 0.5], "prediction_mode": "center"},
                    timestamp,
                )
                stats["max_prediction_buffer"] = max(stats["max_prediction_buffer"], len(window.predictions.buffer))

            def poll():
                if window.controller.camera_state == "failed":
                    raise RuntimeError("Replay failed during soak")
                if not window.controller.is_camera_running():
                    stats["replay_starts"] += 1
                    window.toggle_camera()
                memory.append({"elapsed_s": time.monotonic() - started, "python_bytes": tracemalloc.get_traced_memory()[0]})

            window.controller.backend.image_signal.connect(frame_received)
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
            close_selection_window(window)
            if failures:
                raise RuntimeError("\n".join(failures))
            if stats["frames"] < 1 or stats["max_prediction_buffer"] > window.predictions.max_predictions:
                raise RuntimeError(f"Replay/buffer invariant failed: {stats}")
            return dict(stats, duration_s=time.monotonic() - started, memory_samples=memory,
                        input="synthetic H5 replay with simulated predictions; tracemalloc tracks Python allocations only")
    finally:
        for timer in timers:
            timer.stop()
        if window is not None and not window.shutdown.ready:
            close_selection_window(window)
        tracemalloc.stop()
        sys.excepthook = previous_hook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=int, default=60)
    parser.add_argument("--output", type=Path, default=ROOT / "build/ui_replay_soak.json")
    args = parser.parse_args()
    if args.duration_s < 1:
        parser.error("--duration-s must be positive")
    report = run(args.duration_s)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "memory_samples"}), flush=True)


if __name__ == "__main__":
    main()
