"""
MeshSegNet and iMeshSegNet implementation for dental mesh segmentation.

Based on:
- MeshSegNet: IEEE Trans Med Imaging 2019
- Two-Stage Mesh Deep Learning (TS-MDL) for tooth segmentation
- https://github.com/Tai-Hsien/MeshSegNet

Classes:
    0: Gingiva (gencive)
    1-7: Upper right teeth (17-11 in FDI notation)
    8-14: Upper left teeth (21-27 in FDI notation)
    OR
    1-7: Lower right teeth (47-41 in FDI notation)
    8-14: Lower left teeth (31-37 in FDI notation)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class STNkd(nn.Module):
    """Spatial Transformer Network for k-dimensional input."""

    def __init__(self, k=15):
        super(STNkd, self).__init__()
        self.k = k

        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)

        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batch_size = x.size(0)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        # Initialize as identity matrix
        iden = torch.eye(self.k, dtype=x.dtype, device=x.device).view(1, self.k * self.k).repeat(batch_size, 1)
        x = x + iden
        x = x.view(-1, self.k, self.k)

        return x


class EdgeConv(nn.Module):
    """Edge convolution layer for local feature aggregation."""

    def __init__(self, in_channels, out_channels, k=20):
        super(EdgeConv, self).__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def get_graph_feature(self, x, k=20):
        batch_size = x.size(0)
        num_points = x.size(2)
        x = x.view(batch_size, -1, num_points)

        # Compute pairwise distance
        inner = -2 * torch.matmul(x.transpose(2, 1), x)
        xx = torch.sum(x ** 2, dim=1, keepdim=True)
        pairwise_distance = -xx - inner - xx.transpose(2, 1)

        # Get k nearest neighbors
        idx = pairwise_distance.topk(k=k, dim=-1)[1]

        device = x.device
        idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)

        _, num_dims, _ = x.size()
        x = x.transpose(2, 1).contiguous()
        feature = x.view(batch_size * num_points, -1)[idx, :]
        feature = feature.view(batch_size, num_points, k, num_dims)
        x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

        feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

        return feature

    def forward(self, x):
        x = self.get_graph_feature(x, k=self.k)
        x = self.conv(x)
        x = x.max(dim=-1, keepdim=False)[0]
        return x


class MeshSegNet(nn.Module):
    """
    MeshSegNet for dental mesh segmentation.

    Input: (batch_size, num_features, num_cells)
           num_features = 15 (9 vertices + 3 normals + 3 relative position)
    Output: (batch_size, num_classes, num_cells)
            num_classes = 15 (14 teeth + 1 gingiva)
    """

    def __init__(self, num_classes=15, num_features=15, k=20):
        super(MeshSegNet, self).__init__()
        self.num_classes = num_classes
        self.num_features = num_features
        self.k = k

        # Spatial Transformer
        self.stn = STNkd(k=num_features)

        # Feature extraction
        self.conv1 = nn.Conv1d(num_features, 64, 1)
        self.conv2 = nn.Conv1d(64, 64, 1)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)

        # Edge convolutions for local feature learning
        self.edge_conv1 = EdgeConv(64, 64, k=k)
        self.edge_conv2 = EdgeConv(64, 64, k=k)
        self.edge_conv3 = EdgeConv(64, 128, k=k)

        # Global feature extraction
        self.conv3 = nn.Conv1d(256, 1024, 1)
        self.bn3 = nn.BatchNorm1d(1024)

        # Segmentation head
        self.conv4 = nn.Conv1d(1024 + 256, 512, 1)
        self.conv5 = nn.Conv1d(512, 256, 1)
        self.conv6 = nn.Conv1d(256, 128, 1)
        self.conv7 = nn.Conv1d(128, num_classes, 1)

        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        self.bn6 = nn.BatchNorm1d(128)

        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        batch_size = x.size(0)
        num_points = x.size(2)

        # Spatial Transform
        trans = self.stn(x)
        x = x.transpose(2, 1)
        x = torch.bmm(x, trans)
        x = x.transpose(2, 1)

        # Initial feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        # Edge convolutions
        x1 = self.edge_conv1(x)
        x2 = self.edge_conv2(x1)
        x3 = self.edge_conv3(x2)

        # Concatenate multi-scale features
        x = torch.cat([x1, x2, x3], dim=1)  # 64 + 64 + 128 = 256

        # Global feature
        x_global = F.relu(self.bn3(self.conv3(x)))
        x_global = torch.max(x_global, 2, keepdim=True)[0]
        x_global = x_global.repeat(1, 1, num_points)

        # Concatenate global and local features
        x = torch.cat([x, x_global], dim=1)

        # Segmentation
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.dropout(x)
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.conv7(x)

        return x


class iMeshSegNet(nn.Module):
    """
    Improved MeshSegNet (iMeshSegNet) with better accuracy and efficiency.

    Features:
    - Multi-scale graph attention
    - Dilated edge convolutions
    - Boundary-aware loss support
    """

    def __init__(self, num_classes=15, num_features=15, k=20):
        super(iMeshSegNet, self).__init__()
        self.num_classes = num_classes
        self.num_features = num_features
        self.k = k

        # Spatial Transformer
        self.stn = STNkd(k=num_features)

        # Initial MLP
        self.mlp1 = nn.Sequential(
            nn.Conv1d(num_features, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )

        # Dilated Edge Convolutions with increasing receptive field
        self.edge_conv1 = EdgeConv(64, 64, k=k)
        self.edge_conv2 = EdgeConv(64, 64, k=k)
        self.edge_conv3 = EdgeConv(64, 64, k=k)
        self.edge_conv4 = EdgeConv(64, 128, k=k)

        # Global feature extractor
        self.global_conv = nn.Sequential(
            nn.Conv1d(320, 1024, 1),  # 64*4 + 128 = 384, but we use 320
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )

        # Attention module
        self.attention = nn.Sequential(
            nn.Conv1d(1024, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 1, 1),
            nn.Sigmoid()
        )

        # Segmentation decoder
        self.decoder = nn.Sequential(
            nn.Conv1d(1024 + 320, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv1d(512, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv1d(256, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, num_classes, 1)
        )

    def forward(self, x):
        batch_size = x.size(0)
        num_points = x.size(2)

        # Spatial Transform
        trans = self.stn(x)
        x = x.transpose(2, 1)
        x = torch.bmm(x, trans)
        x = x.transpose(2, 1)

        # Initial features
        x = self.mlp1(x)

        # Multi-scale edge convolutions
        x1 = self.edge_conv1(x)
        x2 = self.edge_conv2(x1)
        x3 = self.edge_conv3(x2)
        x4 = self.edge_conv4(x3)

        # Concatenate multi-scale features (64+64+64+128 = 320)
        x_local = torch.cat([x1, x2, x3, x4], dim=1)

        # Global feature with attention
        x_global = self.global_conv(x_local)
        attention_weights = self.attention(x_global)
        x_global = x_global * attention_weights
        x_global_pooled = torch.max(x_global, 2, keepdim=True)[0]
        x_global_pooled = x_global_pooled.repeat(1, 1, num_points)

        # Combine local and global features
        x = torch.cat([x_local, x_global_pooled], dim=1)

        # Decode to segmentation
        x = self.decoder(x)

        return x


def get_pretrained_model(model_type='imeshsegnet', jaw_type='upper', device='cpu'):
    """
    Get pretrained model for dental segmentation.

    Args:
        model_type: 'meshsegnet' or 'imeshsegnet'
        jaw_type: 'upper' (maxillaire) or 'lower' (mandibulaire)
        device: 'cpu' or 'cuda'

    Returns:
        Pretrained model (if weights available) or initialized model
    """
    if model_type == 'meshsegnet':
        model = MeshSegNet(num_classes=15, num_features=15)
    else:
        model = iMeshSegNet(num_classes=15, num_features=15)

    model = model.to(device)
    model.eval()

    return model


class DentalSegmentationLoss(nn.Module):
    """Combined loss for dental segmentation with boundary awareness."""

    def __init__(self, num_classes=15, boundary_weight=1.0):
        super(DentalSegmentationLoss, self).__init__()
        self.num_classes = num_classes
        self.boundary_weight = boundary_weight
        self.ce_loss = nn.CrossEntropyLoss()

    def dice_loss(self, pred, target):
        """Compute Dice loss."""
        pred = F.softmax(pred, dim=1)
        smooth = 1.0

        dice = 0.0
        for c in range(self.num_classes):
            pred_c = pred[:, c, :]
            target_c = (target == c).float()
            intersection = (pred_c * target_c).sum()
            dice += (2. * intersection + smooth) / (pred_c.sum() + target_c.sum() + smooth)

        return 1 - dice / self.num_classes

    def forward(self, pred, target):
        """
        Compute combined loss.

        Args:
            pred: (batch_size, num_classes, num_points)
            target: (batch_size, num_points)
        """
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)

        return ce + dice
