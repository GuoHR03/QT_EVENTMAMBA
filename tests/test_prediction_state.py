import pytest

from app.prediction_state import PredictionState


def add(state, timestamp):
    return state.add_result({"msg_type": "PREDICTION", "values": [0.2, 0.3]}, timestamp, "center")


def test_retention_is_bounded_without_rendering():
    state = PredictionState(max_predictions=16)
    for timestamp in range(10000):
        assert add(state, timestamp) is not None
        assert len(state.buffer) <= 16
    assert sorted(state.buffer) == list(range(9984, 10000))


def test_delayed_prediction_cannot_displace_newer_results():
    state = PredictionState(max_predictions=2)
    add(state, 100000)
    newest = add(state, 200000)
    add(state, 0)
    assert sorted(state.buffer) == [100000, 200000]
    assert state.match_frame(200000) is newest


def test_duplicate_timestamp_and_clear_for_backward_seek():
    state = PredictionState(max_predictions=1)
    add(state, 1000000)
    replacement = add(state, 1000000)
    assert len(state.buffer) == 1
    assert state.buffer[1000000] is replacement
    state.clear()
    sample = add(state, 0)
    assert state.match_frame(0) is sample


def test_invalid_capacity():
    with pytest.raises(ValueError):
        PredictionState(max_predictions=0)


def test_match_prefers_exact_then_latest_past_and_preserves_future():
    state = PredictionState(interval_ms=20)
    exact = add(state, 100000)
    add(state, 80000)
    future = add(state, 120000)
    assert state.match_frame(100000) is exact
    assert state.match_frame(119999) is exact
    assert state.match_frame(120000) is future
