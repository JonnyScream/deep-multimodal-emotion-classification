import torch
import torch.nn as nn
from typing import Dict, Any

from .backbones.video_encoder import VideoEncoder
from .backbones.eeg_encoder import EEGEncoder
from .backbones.fnirs_encoder import FNIRSEncoder
from .fusion.cross_modal_attention import CrossModalAttentionFusion

class MultimodalEmotionClassifier(nn.Module):
    """
    Top-level nn.Module dynamically instantiating only enabled modalities from config
    and fusing them via Cross-Modal Attention.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.active_modalities = config["data"]["active_modalities"]
        hidden_dim = config["model"].get("hidden_dim", 256)
        num_classes = config["model"].get("num_classes", 4)
        dropout_prob = config["model"].get("dropout", 0.3)

        self.encoders = nn.ModuleDict()

        if "video" in self.active_modalities:
            v_cfg = config["model"].get("video_encoder", {})
            self.encoders["video"] = VideoEncoder(
                output_dim=hidden_dim,
                backbone=v_cfg.get("backbone", "resnet3d_18"),
                pretrained=v_cfg.get("pretrained", True)
            )

        if "eeg" in self.active_modalities:
            e_cfg = config["model"].get("eeg_encoder", {})
            self.encoders["eeg"] = EEGEncoder(
                in_channels=e_cfg.get("in_channels", 7),
                output_dim=hidden_dim,
                d_model=e_cfg.get("d_model", 128),
                n_heads=e_cfg.get("n_heads", 4),
                n_layers=e_cfg.get("n_layers", 2)
            )

        if "fnirs" in self.active_modalities:
            f_cfg = config["model"].get("fnirs_encoder", {})
            self.encoders["fnirs"] = FNIRSEncoder(
                in_channels=f_cfg.get("in_channels", 16),
                output_dim=hidden_dim,
                d_model=f_cfg.get("d_model", 128),
                n_heads=f_cfg.get("n_heads", 4),
                n_layers=f_cfg.get("n_layers", 2)
            )

        f_cfg = config["model"].get("fusion", {})
        mod_dropout = config["model"].get("modality_dropout_prob", 0.15)
        self.fusion = CrossModalAttentionFusion(
            hidden_dim=hidden_dim,
            active_modalities=self.active_modalities,
            n_heads=f_cfg.get("n_heads", 8),
            n_layers=f_cfg.get("n_layers", 2),
            modality_dropout_prob=mod_dropout
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        batch dictionary containing tensors for active modalities.
        """
        features = {}
        for mod in self.active_modalities:
            if mod in batch and mod in self.encoders:
                features[mod] = self.encoders[mod](batch[mod])

        # Fuse features via cross-modal attention
        fused = self.fusion(features, training=self.training)

        # Classification logits
        logits = self.classifier(fused)
        return logits

MultimodalClassifier = MultimodalEmotionClassifier
