"""Anchor 归一化局部特征 + 24 点 max/注意力双路汇总。

以 models/pointnet2_knn_vsa_relative_norm.py 为对照：
第一层输入 [alpha*(p_j-p_c)/(sigma+eps)+beta, p_c]；
第二、三层输入 [alpha*(h_j-h_c)/(sigma+eps)+beta, h_c]。
FPS/KNN、共享 MLP、512/256/128 中心点、最终全局 max 和 VSA 头不变。

每层共享 MLP 后并行计算 24 点逐通道 max 和邻居注意力加权和：
    output = (1-gate)*max + gate*attention, gate=sigmoid(fusion_logit)
每层仅有一个可学习融合标量，初始化 gate=0.5。本模型不含 Mamba。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.models.pointnet.pointnet2_knn_complete import query_knn_point
from backend.models.pointnet._knn_attention import (
    PointNet2SSGKNNVSARelativeNormAttentionPool,
    PointNetSetAbstractionKNNRelativeNormAttentionPool,
)
from backend.models.pointnet._pointnet2_utils import farthest_point_sample, index_points


class PointNetSetAbstractionKNNRelativeNormFusedPool(
    PointNetSetAbstractionKNNRelativeNormAttentionPool
):
    """保持 Anchor 分组和共享 MLP，融合局部 max 与注意力汇总。"""

    def __init__(self, npoint, k, feature_channels, mlp):
        super().__init__(npoint, k, feature_channels, mlp)
        self.fusion_logit = nn.Parameter(torch.zeros(()))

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

        # 两条分支读取完全相同的 MLP 输出 [B, C, 24, S]。
        max_pooled = grouped.max(dim=2).values
        neighbor_values = grouped.permute(0, 3, 2, 1)
        weights = torch.softmax(self.attention(neighbor_values), dim=2)
        attention_pooled = (weights * neighbor_values).sum(dim=2).transpose(1, 2)

        gate = torch.sigmoid(self.fusion_logit)
        pooled = (1.0 - gate) * max_pooled + gate * attention_pooled
        return new_xyz.transpose(1, 2).contiguous(), pooled.contiguous()


class PointNet2SSGKNNVSARelativeNormFusedPool(
    PointNet2SSGKNNVSARelativeNormAttentionPool
):
    def __init__(self, output_dim=1024):
        super().__init__(output_dim=output_dim)
        self.sa1 = PointNetSetAbstractionKNNRelativeNormFusedPool(
            512, 24, 3, [32, 32, 64]
        )
        self.sa2 = PointNetSetAbstractionKNNRelativeNormFusedPool(
            256, 24, 64, [64, 64, 128]
        )
        self.sa3 = PointNetSetAbstractionKNNRelativeNormFusedPool(
            128, 24, 128, [128, 128, 256]
        )


if __name__ == "__main__":
    model = PointNet2SSGKNNVSARelativeNormFusedPool().eval()
    with torch.no_grad():
        prediction, _ = model(torch.randn(2, 3, 1024))
    print(f"pointnet2_knn_vsa_relative_norm_fused_pool: {tuple(prediction.shape)}")
