"""PointNet++ FPS preserves traversal order at every abstraction stage."""

import numpy as np

from backend.model_contract import FPS_STAGE_COUNTS


def farthest_point_indices(points, count, start):
    """Return FPS indices in traversal order, with first-index tie breaking."""
    points = np.asarray(points, dtype=np.float32)
    centroids = np.zeros(count, dtype=np.int64)
    distance = np.full(len(points), np.float32(1e10), dtype=np.float32)
    # Contiguous coordinate rows let each ufunc operate on one compact buffer.
    # Fuse square-and-sum into one contraction, without a temporary squared
    # array. With these contiguous coordinate rows and optimize=False, the
    # float32 accumulation retains (x*x + y*y) + z*z rounding order.
    coordinates = np.ascontiguousarray(points.T)
    scratch = np.empty_like(coordinates)
    squared_distance = np.empty(len(points), dtype=np.float32)
    farthest = int(start)
    for index in range(count):
        centroids[index] = farthest
        np.subtract(coordinates, coordinates[:, farthest, None], out=scratch)
        np.einsum("ij,ij->j", scratch, scratch, out=squared_distance, optimize=False)
        np.minimum(distance, squared_distance, out=distance)
        farthest = int(distance.argmax())
    return centroids


def pointnet_fps_inputs(events, rng=None, starts=None):
    points = np.asarray(events, dtype=np.float32)
    rng = np.random.default_rng() if rng is None else rng
    outputs = []
    for stage, count in enumerate(FPS_STAGE_COUNTS):
        start = int(starts[stage] if starts is not None else rng.integers(len(points)))
        indices = farthest_point_indices(points, count, start)
        outputs.append(indices[None])
        points = points[indices]
    return tuple(outputs)
