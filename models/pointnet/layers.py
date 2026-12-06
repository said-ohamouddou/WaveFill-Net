"""
PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation

Paper: CVPR 2017
Authors: Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas
Source: Implementation adapted from: https://github.com/charlesq34/pointnet
License: MIT
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TNet(nn.Module):
    """T-Net: predicts a k x k transform that canonicalises the input."""

    def __init__(self, k=3):
        super(TNet, self).__init__()
        self.k = k

        self.conv1 = nn.Conv1d(k, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(128, 1024, kernel_size=1, bias=False)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        self.fc1 = nn.Linear(1024, 512, bias=False)
        self.fc2 = nn.Linear(512, 256, bias=False)
        self.fc3 = nn.Linear(256, k * k)

        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        """[B, k, N] -> transform [B, k, k]."""
        batch_size = x.size(0)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = F.adaptive_max_pool1d(x, 1)
        x = x.view(batch_size, -1)

        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)

        # Add identity matrix to stabilize training
        identity = torch.eye(self.k, dtype=x.dtype, device=x.device)
        identity = identity.view(1, self.k * self.k).expand(batch_size, -1)
        x = x + identity

        x = x.view(batch_size, self.k, self.k)

        return x


class FeatureTransformNet(TNet):
    """T-Net in the 64-d feature space."""

    def __init__(self, k=64):
        super(FeatureTransformNet, self).__init__(k=k)

    def get_transform_matrix(self):
        """Placeholder: returns the identity."""
        return torch.eye(self.k).unsqueeze(0)


class PointNetEncoder(nn.Module):
    """PointNet encoder: global feature of a point cloud (optionally per-point features too)."""

    def __init__(self, input_channels=3, feature_transform=True, return_point_features=False):
        super(PointNetEncoder, self).__init__()

        self.input_channels = input_channels
        self.feature_transform = feature_transform
        self.return_point_features = return_point_features

        self.stn = TNet(k=input_channels)

        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)

        if feature_transform:
            self.fstn = FeatureTransformNet(k=64)

        self.conv3 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv4 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
        self.conv5 = nn.Conv1d(128, 1024, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(1024)

    def forward(self, x):
        """[B, C, N] -> (global feature [B, 1024] or with per-point features, input
        transform [B, C, C], feature transform [B, 64, 64] or None)."""
        batch_size, _, num_points = x.size()

        trans_input = self.stn(x)
        x = x.transpose(2, 1)  # [B, N, C]
        x = torch.bmm(x, trans_input)
        x = x.transpose(2, 1)  # Back to [B, C, N]

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        trans_feat = None
        if self.feature_transform:
            trans_feat = self.fstn(x)
            x = x.transpose(2, 1)  # [B, N, 64]
            x = torch.bmm(x, trans_feat)
            x = x.transpose(2, 1)  # Back to [B, 64, N]

        point_features = x.clone()

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))

        global_feature = F.adaptive_max_pool1d(x, 1)
        global_feature = global_feature.view(batch_size, -1)

        if self.return_point_features:
            global_feature_expanded = global_feature.view(batch_size, -1, 1).expand(-1, -1, num_points)
            point_features = torch.cat([point_features, global_feature_expanded], dim=1)
            return global_feature, point_features, trans_input, trans_feat
        else:
            return global_feature, trans_input, trans_feat


class PointNetClassificationHead(nn.Module):
    """PointNet classification head."""

    def __init__(self, input_dim=1024, num_classes=7, dropout=0.5):
        super(PointNetClassificationHead, self).__init__()

        self.fc1 = nn.Linear(input_dim, 512, bias=False)
        self.fc2 = nn.Linear(512, 256, bias=False)
        self.fc3 = nn.Linear(256, num_classes)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        """[B, input_dim] -> [B, num_classes] logits."""
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        x = self.fc3(x)

        return x


def feature_transform_regularizer(trans_feat):
    """Orthogonality penalty ||I - A^T A||_F^2 on the feature transform A [B, K, K]."""
    batch_size, k, _ = trans_feat.size()
    device = trans_feat.device

    identity = torch.eye(k, device=device).unsqueeze(0).expand(batch_size, -1, -1)

    loss = torch.norm(identity - torch.bmm(trans_feat.transpose(2, 1), trans_feat), dim=(1, 2))
    loss = torch.mean(loss)

    return loss * 0.001  # Scale factor as in original paper
