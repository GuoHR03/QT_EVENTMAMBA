"""PointNet++ SSG baseline for event-based pupil VSA regression.

The model accepts event coordinates with shape ``[B, 3, N]`` and returns
a real-valued VSA vector with shape ``[B, output_dim]``.
"""

import torch
import torch.nn as nn

from backend.models.pointnet._pointnet2_utils import PointNetSetAbstraction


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


class PointNet2SSGVSABaseline(nn.Module):
    """PointNet++ single-scale-grouping encoder with a VSA head."""

    def __init__(self, output_dim: int = 1024) -> None:
        super().__init__()
        self.sa1 = PointNetSetAbstraction(
            npoint=512,
            radius=0.2,
            nsample=32,
            in_channel=3,
            mlp=[32, 32, 64],
            group_all=False,
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=256,
            radius=0.4,
            nsample=64,
            in_channel=64 + 3,
            mlp=[64, 64, 128],
            group_all=False,
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=128,
            radius=0.8,
            nsample=128,
            in_channel=128 + 3,
            mlp=[128, 128, 256],
            group_all=False,
        )
        self.head = VSAHead(output_dim)

    def forward(self, points: torch.Tensor):
        xyz1, features1 = self.sa1(points, None)
        xyz2, features2 = self.sa2(xyz1, features1)
        _, features3 = self.sa3(xyz2, features2)
        return self.head(features3.max(dim=-1).values), None


if __name__ == "__main__":
    sample = torch.randn(2, 3, 1024)
    model = PointNet2SSGVSABaseline().eval()
    with torch.no_grad():
        output, _ = model(sample)
    print(f"ssg: {tuple(output.shape)}")
