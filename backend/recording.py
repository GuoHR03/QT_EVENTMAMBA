import os
import logging
import sys
import time
from pathlib import Path


class RawRecorder:
    def __init__(self, clock=None, output_dir=None):
        self.clock = clock or time.strftime
        self.output_dir = output_dir
        self.is_recording = False
        self.last_path = None

    def start(self, device):
        if self.is_recording:
            return True
        events_stream = self._events_stream(device)
        if events_stream is None:
            self.is_recording = False
            return False

        timestamp = self.clock("%Y%m%d_%H%M%S")
        output_dir = self.output_dir
        if output_dir is None:
            output_dir = default_record_dir()
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = _reserve_recording_path(directory, timestamp)
        try:
            self.is_recording = bool(events_stream.log_raw_data(str(path)))
            if self.is_recording:
                self.last_path = path
        finally:
            if not self.is_recording:
                # Only remove our empty reservation; retain any SDK output.
                try:
                    if path.stat().st_size == 0:
                        path.unlink()
                except OSError:
                    logging.getLogger(__name__).warning("Could not clean empty recording reservation: %s", path)
        return self.is_recording

    def stop(self, device):
        events_stream = self._events_stream(device)
        if events_stream is None:
            self.is_recording = False
            return False

        events_stream.stop_log_raw_data()
        self.is_recording = False
        return True

    @staticmethod
    def _events_stream(device):
        if device is None:
            return None
        return device.get_i_events_stream()


def _reserve_recording_path(directory, timestamp):
    suffix = 0
    while True:
        ending = "" if suffix == 0 else f"_{suffix:03d}"
        path = directory / f"recording_{timestamp}{ending}.raw"
        try:
            with path.open("xb"):
                pass
            return path
        except FileExistsError:
            suffix += 1


def default_record_dir(project_root=None):
    if not getattr(sys, "frozen", False):
        root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
        return root / "record"
    environ = os.environ
    preferred_root = environ.get("LOCALAPPDATA") or environ.get("APPDATA")
    if preferred_root:
        return Path(preferred_root) / "UI_Event" / "record"
    return Path.home() / "UI_Event" / "record"
