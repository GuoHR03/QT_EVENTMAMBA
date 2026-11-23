"""KNN PointNet++ encoder with a direct five-parameter ellipse head."""

import torch
import torch.nn as nn

from backend.models.pointnet._pointnet2_utils import farthest_point_sample, square_distance
from backend.models.pointnet.pointnet2_knn_complete import (
    PointNetSetAbstractionKNN as _SharedKNNAbstraction,
)


def query_knn_point(k, xyz, new_xyz):
    count = min(k, xyz.shape[1])
    indices = square_distance(new_xyz, xyz).topk(
        count, dim=-1, largest=False, sorted=True,
    ).indices
    if count < k:
        indices = torch.cat(
            [indices, indices[..., :1].expand(*indices.shape[:-1], k - count)],
            dim=-1,
        )
    return indices


class PointNetSetAbstractionKNN(_SharedKNNAbstraction):
    """Share the encoder while preserving this module's sampling hooks."""

    def _sample_points(self, xyz):
        return farthest_point_sample(xyz, self.npoint)

    def _query_neighbors(self, xyz, new_xyz):
        return query_knn_point(self.k, xyz, new_xyz)


class PointNet2SSGKNNDirectBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa1 = PointNetSetAbstractionKNN(512, 24, 3, [32, 32, 64])
        self.sa2 = PointNetSetAbstractionKNN(256, 24, 64 + 3, [64, 64, 128])
        self.sa3 = PointNetSetAbstractionKNN(128, 24, 128 + 3, [128, 128, 256])
        self.head = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 5),
        )

    def forward(self, points: torch.Tensor):
        xyz1, features1 = self.sa1(points, None)
        xyz2, features2 = self.sa2(xyz1, features1)
        _, features3 = self.sa3(xyz2, features2)
        return self.head(features3.max(dim=-1).values), None
