#VSA-POINTNET

import torch
import torch.nn as nn
from backend.models.pointnet._pointnet_utils import PointNetEncoder

class VSAHead(nn.Module):
    def __init__(self, output_dim=1024):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, output_dim),
        )

    def forward(self, features):
        return self.layers(features)

class PointNetVSABaseline(nn.Module):
    def __init__(self, output_dim=1024, input_channels=3):
        super().__init__()
        self.encoder = PointNetEncoder(
            global_feat=True,
            feature_transform=True,
            channel=input_channels,
        )
        self.head = VSAHead(output_dim)

    def forward(self, x: torch.Tensor):
        features, _, feature_transform = self.encoder(x)
        x = self.head(features)
        return x, feature_transform


class get_loss(nn.Module):
    def __init__(self, transform_weight=0.001):
        super().__init__()
        self.transform_weight = transform_weight
        self.regression_loss = nn.SmoothL1Loss()

    def forward(self, prediction, target, feature_transform):
        loss = self.regression_loss(prediction, target)
        if feature_transform is None or self.transform_weight <= 0:
            return loss
        channels = feature_transform.size(1)
        identity = torch.eye(
            channels,
            device=feature_transform.device,
            dtype=feature_transform.dtype,
        ).unsqueeze(0)
        difference = torch.bmm(
            feature_transform, feature_transform.transpose(2, 1)
        ) - identity
        regularization = torch.linalg.matrix_norm(
            difference, ord="fro", dim=(-2, -1)
        ).mean()
        return loss + self.transform_weight * regularization
