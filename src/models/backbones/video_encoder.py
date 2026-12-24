import torch
import torch.nn as nn
import timm

class VideoEncoder(nn.Module):
    """
    Video / Speckle encoder using 3D ResNet or 2D CNN + Temporal Attention / VideoMAE wrapper.
    Input: [B, C, T, H, W]
    Output: [B, hidden_dim]
    """
    def __init__(self, output_dim: int = 256, backbone: str = "resnet3d_18", pretrained: bool = True):
        super().__init__()
        self.backbone_type = backbone
        
        if backbone == "resnet3d_18":
            # Using 3D ResNet from timm or torchvision, or a lightweight 3D CNN baseline
            try:
                import torchvision.models.video as models_video
                self.net = models_video.r3d_18(pretrained=pretrained)
                # Replace final FC
                in_features = self.net.fc.in_features
                self.net.fc = nn.Identity()
                self.proj = nn.Linear(in_features, output_dim)
            except Exception:
                # Fallback simple 3D CNN
                self.net = nn.Sequential(
                    nn.Conv3d(3, 32, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3)),
                    nn.BatchNorm3d(32),
                    nn.ReLU(),
                    nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
                    nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
                    nn.BatchNorm3d(64),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool3d((1, 1, 1)),
                    nn.Flatten()
                )
                self.proj = nn.Linear(64, output_dim)
        else:
            # 2D CNN per frame + temporal mean pooling / attention
            self.encoder2d = timm.create_model("resnet18", pretrained=pretrained, num_classes=0)
            in_features = self.encoder2d.num_features
            self.proj = nn.Linear(in_features, output_dim)
            self.net = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: [B, C, T, H, W]
        """
        if self.net is not None and self.backbone_type == "resnet3d_18":
            features = self.net(x)
            out = self.proj(features)
        else:
            b, c, t, h, w = x.shape
            # Reshape to [B * T, C, H, W]
            x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            feat_2d = self.encoder2d(x_2d) # [B * T, feat_dim]
            feat_2d = feat_2d.reshape(b, t, -1)
            # Temporal mean pooling
            feat_temporal = feat_2d.mean(dim=1) # [B, feat_dim]
            out = self.proj(feat_temporal)
        return out
