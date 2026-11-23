"""Experiment B: EventMamba LocalGrouper features in a PointNet++ backbone.

The feature construction matches LocalGrouper(use_xyz=False, normalize='anchor'):
KNN is selected in coordinate space; each neighbor feature is normalized after
subtracting the sampled center feature; the center feature is concatenated.
At stage one, the feature itself is the raw (time, x, y) coordinate. PointNet++
shared MLP and max pooling remain in place instead of EventMamba attention and
Mamba blocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.models.pointnet.pointnet2_knn_complete import (
    PointNetSetAbstractionKNN,
    VSAHead,
    query_knn_point,
)
from backend.models.pointnet._pointnet2_utils import farthest_point_sample, index_points


class PointNetSetAbstractionKNNRelativeNorm(PointNetSetAbstractionKNN):
    """PointNet++ SA with EventMamba anchor feature construction."""

    def __init__(self, npoint, k, feature_channels, mlp):
        super().__init__(npoint, k, 2 * feature_channels, mlp)
        self.feature_channels = feature_channels
        self.affine_alpha = nn.Parameter(torch.ones(1, 1, 1, feature_channels))
        self.affine_beta = nn.Parameter(torch.zeros(1, 1, 1, feature_channels))

    def forward(self, xyz, points):
        xyz = xyz.transpose(1, 2).contiguous()
        features = xyz if points is None else points.transpose(1, 2).contiguous()
        if features.shape[-1] != self.feature_channels:
            raise ValueError("point feature channels do not match the stage")

        sample_indices = farthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, sample_indices)
        center_features = index_points(features, sample_indices)
        neighbor_indices = query_knn_point(self.k, xyz, new_xyz)
        neighbor_features = index_points(features, neighbor_indices)

        differences = neighbor_features - center_features.unsqueeze(2)
        batch_size = xyz.shape[0]
        std = differences.reshape(batch_size, -1).std(
            dim=-1, keepdim=True
        ).reshape(batch_size, 1, 1, 1)
        normalized = self.affine_alpha * (differences / (std + 1e-5)) + self.affine_beta
        repeated_center = center_features.unsqueeze(2).expand(-1, -1, self.k, -1)
        grouped = torch.cat((normalized, repeated_center), dim=-1)

        grouped = grouped.permute(0, 3, 2, 1).contiguous()
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            grouped = F.relu(bn(conv(grouped)))
        return new_xyz.transpose(1, 2).contiguous(), grouped.max(dim=2).values


class PointNet2SSGKNNVSARelativeNorm(torch.nn.Module):
    """PointNet++ hierarchy using EventMamba anchor grouping at every stage."""

    def __init__(self, output_dim=1024):
        super().__init__()
        self.sa1 = PointNetSetAbstractionKNNRelativeNorm(512, 24, 3, [32, 32, 64])
        self.sa2 = PointNetSetAbstractionKNNRelativeNorm(256, 24, 64, [64, 64, 128])
        self.sa3 = PointNetSetAbstractionKNNRelativeNorm(128, 24, 128, [128, 128, 256])
        self.head = VSAHead(output_dim)

    def forward(self, points):
        xyz1, features1 = self.sa1(points, None)
        xyz2, features2 = self.sa2(xyz1, features1)
        _, features3 = self.sa3(xyz2, features2)
        return self.head(features3.max(dim=-1).values), None


if __name__ == "__main__":
    model = PointNet2SSGKNNVSARelativeNorm().eval()
    with torch.no_grad():
        prediction, _ = model(torch.randn(2, 3, 1024))
    print(f"pointnet2_knn_vsa_relative_norm: {tuple(prediction.shape)}")
