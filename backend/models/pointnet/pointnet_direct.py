"""PointNet encoder with a direct five-parameter ellipse head."""

import torch
import torch.nn as nn

from backend.models.pointnet._pointnet_utils import PointNetEncoder


class PointNetDirectBaseline(nn.Module):
    def __init__(self, input_channels=3):
        super().__init__()
        self.encoder = PointNetEncoder(
            global_feat=True, feature_transform=True, channel=input_channels,
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 5),
        )

    def forward(self, points: torch.Tensor):
        features, _, feature_transform = self.encoder(points)
        return self.head(features), feature_transform
