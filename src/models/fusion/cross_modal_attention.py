import torch
import torch.nn as nn
import random
from typing import Dict, List

class CrossModalAttentionFusion(nn.Module):
    """
    Cross-Modal Attention Fusion module with learnable modality embeddings
    and Modality Dropout for robustness during training.
    """
    def __init__(self, hidden_dim: int = 256, active_modalities: List[str] = None, n_heads: int = 8, n_layers: int = 2, modality_dropout_prob: float = 0.15):
        super().__init__()
        self.active_modalities = active_modalities or ["video", "eeg", "fnirs"]
        self.hidden_dim = hidden_dim
        self.modality_dropout_prob = modality_dropout_prob

        # Learnable modality embeddings for identification
        self.modality_embeddings = nn.ParameterDict({
            mod: nn.Parameter(torch.randn(1, 1, hidden_dim)) for mod in self.active_modalities
        })

        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, modality_features: Dict[str, torch.Tensor], training: bool = True) -> torch.Tensor:
        """
        modality_features: dict mapping modality name -> tensor of shape [B, hidden_dim]
        Returns fused representation tensor of shape [B, hidden_dim]
        """
        batch_size = next(iter(modality_features.values())).shape[0]
        tokens = []

        # Modality Dropout during training: randomly zero out or drop modalities
        dropped_modalities = set()
        if training and self.modality_dropout_prob > 0.0:
            for mod in list(modality_features.keys()):
                if random.random() < self.modality_dropout_prob:
                    dropped_modalities.add(mod)

        for mod, feat in modality_features.items():
            if mod in dropped_modalities and len(modality_features) - len(dropped_modalities) > 0:
                continue # Skip dropped modality
            
            # Reshape feat to [B, 1, hidden_dim] and add modality embedding
            feat_expanded = feat.unsqueeze(1)
            if mod in self.modality_embeddings:
                feat_expanded = feat_expanded + self.modality_embeddings[mod]
            tokens.append(feat_expanded)

        if not tokens:
            # Fallback if all modalities dropped: use zeros
            return torch.zeros(batch_size, self.hidden_dim, device=next(iter(modality_features.values())).device)

        # Concatenate tokens along sequence dimension: [B, N_modalities, hidden_dim]
        x = torch.cat(tokens, dim=1)
        x = self.layer_norm(x)

        # Apply transformer cross-modal attention
        x = self.transformer(x)

        # Global average pooling over modalities
        fused = x.mean(dim=1)
        return fused
