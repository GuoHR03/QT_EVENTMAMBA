"""Standalone PointNet++ SSG VSA baseline with KNN local grouping."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.models.pointnet._pointnet2_utils import (
    farthest_point_sample,
    index_points,
    square_distance,
)


class VSAHead(nn.Module):
    def __init__(self, output_dim: int = 1024) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def query_knn_point(k: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Return indices of the K closest input points for each sampled point."""
    if k <= 0 or xyz.shape[1] == 0:
        raise ValueError("k and the number of input points must be positive")
    count = min(k, xyz.shape[1])
    indices = square_distance(new_xyz, xyz).topk(
        count, dim=-1, largest=False, sorted=True
    ).indices
    if count < k:
        indices = torch.cat(
            [indices, indices[..., :1].expand(*indices.shape[:-1], k - count)],
            dim=-1,
        )
    return indices


class PointNetSetAbstractionKNN(nn.Module):
    """Single-scale PointNet++ abstraction with KNN grouping."""

    def __init__(self, npoint, k, in_channel, mlp):
        super().__init__()
        self.npoint = npoint
        self.k = k
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel

    def forward(self, xyz, points):
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        new_xyz = index_points(xyz, self._sample_points(xyz))
        indices = self._query_neighbors(xyz, new_xyz)
        grouped_xyz = index_points(xyz, indices) - new_xyz.unsqueeze(2)
        new_points = (
            torch.cat([grouped_xyz, index_points(points, indices)], dim=-1)
            if points is not None else grouped_xyz
        )

        new_points = new_points.permute(0, 3, 2, 1)
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)))
        return new_xyz.permute(0, 2, 1), new_points.max(dim=2).values

    def _sample_points(self, xyz):
        return farthest_point_sample(xyz, self.npoint)

    def _query_neighbors(self, xyz, new_xyz):
        return query_knn_point(self.k, xyz, new_xyz)


class PointNet2SSGKNNVSABaseline(torch.nn.Module):
    """Single-scale KNN PointNet++ encoder with a VSA regression head."""

    def __init__(self, output_dim: int = 1024) -> None:
        super().__init__()
        self.sa1 = PointNetSetAbstractionKNN(512, 24, 3, [32, 32, 64])
        self.sa2 = PointNetSetAbstractionKNN(256, 24, 64 + 3, [64, 64, 128])
        self.sa3 = PointNetSetAbstractionKNN(128, 24, 128 + 3, [128, 128, 256])
        self.head = VSAHead(output_dim)

    def forward(self, points: torch.Tensor):
        xyz1, features1 = self.sa1(points, None)
        xyz2, features2 = self.sa2(xyz1, features1)
        _, features3 = self.sa3(xyz2, features2)
        return self.head(features3.max(dim=-1).values), None




if __name__ == "__main__":
    sample = torch.randn(2, 3, 1024)
    model = PointNet2SSGKNNVSABaseline().eval()
    with torch.no_grad():
        output, _ = model(sample)
    print(f"ssg_knn: {tuple(output.shape)}")
