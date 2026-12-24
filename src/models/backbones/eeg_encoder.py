import torch
import torch.nn as nn

class EEGEncoder(nn.Module):
    """
    Multi-scale 1D-CNN + Transformer encoder for EEG time-series signals.
    Input: [B, C_eeg, T_eeg] (e.g., [B, 7, 1000])
    Output: [B, output_dim]
    """
    def __init__(self, in_channels: int = 7, output_dim: int = 256, d_model: int = 128, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        # Multi-scale 1D convolutions
        self.conv1 = nn.Conv1d(in_channels, d_model // 2, kernel_size=15, stride=2, padding=7)
        self.conv2 = nn.Conv1d(in_channels, d_model // 2, kernel_size=31, stride=2, padding=15)
        self.bn = nn.BatchNorm1d(d_model)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool1d(kernel_size=2, stride=2)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.proj = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: [B, C, T]
        """
        out1 = self.conv1(x)
        out2 = self.conv2(x)
        out = torch.cat([out1, out2], dim=1) # [B, d_model, T_reduced]
        out = self.bn(out)
        out = self.relu(out)
        out = self.maxpool(out)

        # Transformer expects [B, T, D]
        out = out.permute(0, 2, 1)
        out = self.transformer(out)
        
        # Global average pooling across time
        out = out.mean(dim=1)
        return self.proj(out)
