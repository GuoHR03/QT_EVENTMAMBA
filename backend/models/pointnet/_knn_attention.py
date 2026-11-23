"""以 relative_norm 为基线，只替换每个 24 点邻域的汇总方式。

三层均用坐标 FPS/KNN 选 24 个邻居；第一层输入为
    [alpha * (p_j - p_c) / (sigma + eps) + beta, p_c]
第二、三层输入为
    [alpha * (h_j - h_c) / (sigma + eps) + beta, h_c]
邻居经过与 relative_norm 相同的共享 MLP 后，使用每个邻居一个分数的
softmax 加权求和，代替 max pooling。中心点采样数、通道数、最终全局
max 和 VSA 输出头均与 relative_norm 一致；本实验不加入 Mamba。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.models.pointnet.pointnet2_knn_complete import query_knn_point
from backend.models.pointnet._knn_anchor import (
    PointNet2SSGKNNVSARelativeNorm,
    PointNetSetAbstractionKNNRelativeNorm,
)
from backend.models.pointnet._pointnet2_utils import farthest_point_sample, index_points


class PointNetSetAbstractionKNNRelativeNormAttentionPool(
    PointNetSetAbstractionKNNRelativeNorm
):
    """复用 Anchor 归一化与共享 MLP，只更换邻域汇总。"""

    def __init__(self, npoint, k, feature_channels, mlp):
        super().__init__(npoint, k, feature_channels, mlp)
        self.attention = nn.Linear(mlp[-1], 1)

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

        # [B, C, K, S] -> [B, S, K, C]；softmax 仅在 24 个邻居维度上计算。
        neighbor_values = grouped.permute(0, 3, 2, 1)
        weights = torch.softmax(self.attention(neighbor_values), dim=2)
        pooled = (weights * neighbor_values).sum(dim=2)
        return new_xyz.transpose(1, 2).contiguous(), pooled.transpose(1, 2).contiguous()


class PointNet2SSGKNNVSARelativeNormAttentionPool(PointNet2SSGKNNVSARelativeNorm):
    def __init__(self, output_dim=1024):
        super().__init__(output_dim=output_dim)
        self.sa1 = PointNetSetAbstractionKNNRelativeNormAttentionPool(
            512, 24, 3, [32, 32, 64]
        )
        self.sa2 = PointNetSetAbstractionKNNRelativeNormAttentionPool(
            256, 24, 64, [64, 64, 128]
        )
        self.sa3 = PointNetSetAbstractionKNNRelativeNormAttentionPool(
            128, 24, 128, [128, 128, 256]
        )


if __name__ == "__main__":
    model = PointNet2SSGKNNVSARelativeNormAttentionPool().eval()
    with torch.no_grad():
        prediction, _ = model(torch.randn(2, 3, 1024))
    print(f"pointnet2_knn_vsa_relative_norm_attention_pool: {tuple(prediction.shape)}")
