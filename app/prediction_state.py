from typing import Dict, Optional

from .prediction_overlay import PredictionSample, parse_prediction_result, select_prediction_for_frame


class PredictionState:
    def __init__(self, interval_ms: int = 20, *, max_predictions: int = 256):
        if max_predictions < 1:
            raise ValueError("max_predictions must be positive")
        self.interval_ms = interval_ms
        self.max_predictions = max_predictions
        self.buffer: Dict[int, PredictionSample] = {}

    def clear(self) -> None:
        self.buffer.clear()

    def add_result(self, result: object, timestamp: int, mode: str) -> Optional[PredictionSample]:
        prediction = parse_prediction_result(result, mode)
        if prediction is None:
            return None
        self.buffer[timestamp] = prediction
        # Bound retention even while rendering is paused. Evict by sensor time,
        # so delayed network results cannot displace newer predictions.
        overflow = len(self.buffer) - self.max_predictions
        if overflow > 0:
            for oldest in sorted(self.buffer)[:overflow]:
                del self.buffer[oldest]
        return prediction

    def match_frame(self, timestamp: int) -> Optional[PredictionSample]:
        return select_prediction_for_frame(
            self.buffer,
            timestamp,
            self.interval_ms,
        )
