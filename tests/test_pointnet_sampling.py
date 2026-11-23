import numpy as np
import pytest

from backend.pointnet_sampling import pointnet_fps_inputs


def reference_fps(points, count, start):
    indices = np.zeros(count, dtype=np.int64)
    distance = np.full(len(points), np.float32(1e10), dtype=np.float32)
    farthest = start
    for index in range(count):
        indices[index] = farthest
        delta = points - points[farthest]
        distance = np.minimum(distance, np.sum(delta * delta, axis=1))
        farthest = int(np.argmax(distance))
    return indices


@pytest.mark.parametrize("kind", ["random", "ties", "zeros", "large", "noncontiguous", "near_ties"])
def test_optimized_sampling_preserves_all_stages_and_tie_breaking(kind):
    events = np.random.default_rng(7).random((1024, 3), dtype=np.float32)
    if kind == "ties":
        events = np.tile(np.eye(3, dtype=np.float32), (342, 1))[:1024]
    elif kind == "zeros":
        events[:] = 0
    elif kind == "large":
        events *= np.float32(1e4)
    elif kind == "noncontiguous":
        events = np.repeat(events, 2, axis=0)[::2]
    elif kind == "near_ties":
        events = np.tile(np.eye(3, dtype=np.float32), (342, 1))[:1024]
        events[::2] = np.nextafter(events[::2], np.float32(1))
    starts = [7, 15, 23]
    actual = pointnet_fps_inputs(events, starts=starts)
    points = events
    for stage, count in enumerate((512, 256, 128)):
        expected = reference_fps(points, count, starts[stage])
        np.testing.assert_array_equal(actual[stage][0], expected)
        points = points[expected]


@pytest.mark.parametrize("seed", range(10))
def test_sampling_matches_reference_for_different_inputs_and_starts(seed):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(1024, 3)).astype(np.float32)
    starts = [int(rng.integers(n)) for n in (1024, 512, 256)]
    for indices, count, start in zip(pointnet_fps_inputs(points, starts=starts),
                                     (512, 256, 128), starts):
        expected = reference_fps(points, count, start)
        np.testing.assert_array_equal(indices[0], expected)
        points = points[expected]
