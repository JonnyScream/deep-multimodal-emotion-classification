import torch
import torch.nn as nn

class FNIRSEncoder(nn.Module):
    """
    Temporal Transformer / 1D CNN encoder for fNIRS hemodynamic sequences.
    Input: [B, C_fnirs, T_fnirs] (e.g., [B, 16, 40])
    Output: [B, output_dim]
    """
    def __init__(self, in_channels: int = 16, output_dim: int = 256, d_model: int = 128, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, d_model, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm1d(d_model)
        self.relu = nn.ReLU()

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.proj = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: [B, C, T]
        """
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)

        # Transformer expects [B, T, D]
        out = out.permute(0, 2, 1)
        out = self.transformer(out)

        out = out.mean(dim=1)
        return self.proj(out)
