
 ▝▜▄     Gemini CLI v0.74.1
   ▝▜▄
  ▗▟▀    Authenticated with gemini-api-key /auth
 ▝▀


ℹ Positional arguments now default to interactive mode. To run in non-interactive mode, use the --prompt (-p) flag.

 > cli


  ✓  ReadFile  README.md → Read lines 1-100 of 174 from README.md
  ✓  ReadFile  SPEC.md
  ✓  ReadFolder  Data acquisition → Found 4 item(s).
  ✓  FindFiles  '**/*' → Found 10 matching file(s)

 ▝▜▄     Gemini CLI v0.74.1
   ▝▜▄
  ▗▟▀    Authenticated with gemini-api-key /auth
 ▝▀


ℹ Positional arguments now default to interactive mode. To run in non-interactive mode, use the --prompt (-p) flag.

 > cli


  ✓  ReadFile  README.md → Read lines 1-100 of 174 from README.md
  ✓  ReadFile  SPEC.md
  ✓  ReadFolder  Data acquisition → Found 4 item(s).
  ✓  FindFiles  '**/*' → Found 10 matching file(s)

✦ We are set up in the deep-multimodal-emotion-classification workspace.

  The repository currently contains the Data Acquisition pipeline (multimodal_recorder.py, convert_to_mp4.py, visualize_session.py) and the full architectural specification for the machine
  learning framework (SPEC.md).

  How would you like to proceed? We can begin implementing the modular PyTorch framework (configs, preprocessing, backbones, fusion, and training scripts) as specified in SPEC.md, or inspect
  existing data and tools.

 > gemini "Read SPEC.md and build the modular repository structure and initial code."


  Building Modular Repository Structure and Code:
  Build the complete modular PyTorch research framework for deep multimodal emotion classification according to SPEC.md, including configs, data processing, model backbones, fusion, training,
  evaluation, and entrypoint scripts.

  ✓  ReadFile  environment.yml
  ✓  WriteFile  requirements.txt → Accepted (+16, -0)

       1 torch>=2.2.0
       2 torchvision>=0.17.0
       3 transformers>=4.38.0
       4 timm>=0.9.16
       5 numpy>=1.26.0
       6 scipy>=1.12.0
       7 pandas>=2.2.0
       8 pyyaml>=6.0.1
       9 scikit-learn>=1.4.0
      10 mne>=1.7.0
      11 opencv-python>=4.9.0
      12 tensorboard>=2.15.0
      13 wandb>=0.16.3
      14 matplotlib>=3.8.0
      15 joblib>=1.3.0
      16 pylsl>=1.16.2

  ✓  WriteFile  base_config.yaml → Accepted (+76, -0)

       1 # Base configuration for Multimodal Emotion Classification
       2
       3 experiment:
       4   name: "multimodal_emotion_baseline"
       5   seed: 42
       6   output_dir: "./outputs"
       7   device: "cuda"  # "cuda" or "cpu"
       8
       9 data:
      10   base_output_dir: "./Experiments" # Or wherever recorded sessions are stored
      11   active_modalities: ["video", "eeg", "fnirs"]  # Subset: ["video"], ["eeg"], ["fnirs"], or any combination
      12   video_mode: "raw"  # "raw" or "speckle" (Laser Speckle Contrast / Blood Flow)
      13   image_size: [224, 224]
      14   fps: 150
      15
      16   # Temporal parameters & HRF lag
      17   window_sec: 4.0
      18   stride_sec: 1.0
      19   modality_lags_sec:
      20     video: 0.0
      21     eeg: 0.0
      22     fnirs: 4.0  # Hemodynamic Response Function delay offset for fNIRS
      23
      24   preprocessing:
      25     eeg_bandpass: [1.0, 45.0]
      26     fnirs_bandpass: [0.01, 0.20]
      27     eeg_active_channels: [0, 1, 2, 3, 4, 5, 7] # Exclude disconnected channel 6
      28     zscore_per_session: true
      29
      30   split:
      31     strategy: "loso"  # "loso" (Leave-One-Subject-Out) or "group_kfold"
      32     n_splits: 5
      33     test_size: 0.2
      34
      35 model:
      36   num_classes: 4  # 0=Rest, 1=Positive, 2=Neutral, 3=Disgust
      37   hidden_dim: 256
      38   dropout: 0.3
      39   modality_dropout_prob: 0.15 # Robustness via random modality dropping during training
      40
      41   video_encoder:
      42     backbone: "videomae_small"  # options: "videomae_small", "resnet3d_18"
      43     pretrained: true
      44     freeze_backbone: false
      45
      46   eeg_encoder:
      47     backbone: "eeg_cnn_transformer"  # multi-scale 1D-CNN + Transformer
      48     in_channels: 7
      49     seq_len: 1000 # 4s @ 250Hz
      50     d_model: 128
      51     n_heads: 4
      52     n_layers: 2
      53
      54   fnirs_encoder:
      55     backbone: "fnirs_transformer"  # Temporal Transformer / 1D-ResNet
      56     in_channels: 16 # e.g. HbO + HbR channels
      57     d_model: 128
      58     n_heads: 4
      59     n_layers: 2
      60
      61   fusion:
      62     type: "cross_modal_attention"
      63     n_heads: 8
      64     n_layers: 2
      65
      66 training:
      67   batch_size: 8
      68   epochs: 30
      69   lr: 0.0001
      70   weight_decay: 0.01
      71   warmup_epochs: 3
      72   gradient_accumulation_steps: 2
      73   mixed_precision: true
      74   early_stopping_patience: 7
      75   class_weighted_loss: true
      76   save_top_k: 3

  ✓  WriteFile  audit_config.yaml → Accepted (+11, -0)

       1 # Configuration for data quality audit and baseline separability checks
       2
       3 audit:
       4   base_output_dir: "./Experiments"
       5   max_sessions: 50
       6   sync_jitter_threshold_ms: 15.0
       7   snr_threshold_db: 3.0
       8   linear_probe:
       9     test_size: 0.2
      10     cv_folds: 5
      11   output_report_path: "./outputs/data_audit_report.json"

  ✓  WriteFile  __init__.py → Accepted (+4, -0)

      1 from .preprocessing import preprocess_eeg, preprocess_fnirs, zscore_normalize
      2 from .speckle_transforms import compute_laser_speckle_contrast, apply_video_transforms
      3 from .window_builder import MultimodalWindowBuilder
      4 from .dataset import MultimodalDataset, get_train_val_loaders

  ✓  WriteFile  preprocessing.py → Accepted (+47, -0)

       1 import numpy as np
       2 import scipy.signal as signal
       3
       4 def butter_bandpass(lowcut, highcut, fs, order=4):
       5     nyq = 0.5 * fs
       6     low = lowcut / nyq
       7     high = highcut / nyq
       8     b, a = signal.butter(order, [low, high], btype='band')
       9     return b, a
      10
      11 def apply_bandpass_filter(data, lowcut, highcut, fs, order=4):
      12     """
      13     Apply Butterworth bandpass filter along axis 0 (time).
      14     data shape: [N_samples, N_channels] or [N_samples]
      15     """
      16     b, a = butter_bandpass(lowcut, highcut, fs, order=order)
      17     if data.ndim == 1:
      18         return signal.filtfilt(b, a, data)
      19     else:
      20         return signal.filtfilt(b, a, data, axis=0)
      21
      22 def preprocess_eeg(eeg_data: np.ndarray, fs: float = 250.0, lowcut: float = 1.0, highcut: float = 45.0, active_channels: list = None) -> np.ndarray:
      23     """
      24     Preprocess raw EEG data: select active channels and apply bandpass filter (1-45 Hz).
      25     eeg_data shape: [N_samples, N_total_channels] (e.g. 8 channels)
      26     """
      27     if active_channels is not None:
      28         eeg_data = eeg_data[:, active_channels]
      29
      30     filtered = apply_bandpass_filter(eeg_data, lowcut, highcut, fs, order=4)
      31     return filtered.astype(np.float32)
      32
      33 def preprocess_fnirs(fnirs_data: np.ndarray, fs: float = 10.17, lowcut: float = 0.01, highcut: float = 0.20) -> np.ndarray:
      34     """
      35     Preprocess fNIRS data: apply bandpass filter (0.01-0.2 Hz) to remove slow drifts and high frequency noise.
      36     fnirs_data shape: [N_samples, N_channels]
      37     """
      38     filtered = apply_bandpass_filter(fnirs_data, lowcut, highcut, fs, order=4)
      39     return filtered.astype(np.float32)
      40
      41 def zscore_normalize(data: np.ndarray, axis: int = 0, eps: float = 1e-8) -> np.ndarray:
      42     """
      43     Z-score normalization per session or channel.
      44     """
      45     mean = np.mean(data, axis=axis, keepdims=True)
      46     std = np.std(data, axis=axis, keepdims=True)
      47     return (data - mean) / (std + eps)

  ✓  WriteFile  speckle_transforms.py → Accepted (+56, -0)

       1 import numpy as np
       2 import cv2
       3 import torch
       4
       5 def compute_laser_speckle_contrast(video_frames: np.ndarray, kernel_size: int = 5) -> np.ndarray:
       6     """
       7     Compute Laser Speckle Contrast (LSC) or Blood Flow Index approximation.
       8     K = std(I) / mean(I) over a local spatial window.
       9     video_frames shape: [N_frames, H, W, 3] (uint8 or float)
      10     Returns speckle contrast frames: [N_frames, H, W, 3] (float32)
      11     """
      12     if video_frames.dtype == np.uint8:
      13         frames = video_frames.astype(np.float32) / 255.0
      14     else:
      15         frames = video_frames.copy()
      16
      17     n_frames, h, w, c = frames.shape
      18     speckle_output = np.zeros_like(frames)
      19
      20     # Use uniform filter / box filter for local mean and mean of squares
      21     for t in range(n_frames):
      22         for ch in range(c):
      23             img = frames[t, :, :, ch]
      24             mean = cv2.blur(img, (kernel_size, kernel_size))
      25             mean_sq = cv2.blur(img ** 2, (kernel_size, kernel_size))
      26             variance = np.maximum(mean_sq - mean ** 2, 0.0)
      27             std = np.sqrt(variance)
      28             # Speckle contrast K = std / mean
      29             with np.errstate(divide='ignore', invalid='ignore'):
      30                 k = std / (mean + 1e-6)
      31                 k = np.nan_to_num(k, nan=0.0, posinf=1.0, neginf=0.0)
      32             speckle_output[t, :, :, ch] = k
      33
      34     return speckle_output.astype(np.float32)
      35
      36 def apply_video_transforms(frames: np.ndarray, mode: str = "raw", image_size: tuple = (224, 224)) -> torch.Tensor:
      37     """
      38     Transform video frames:
      39     - mode: "raw" or "speckle"
      40     - resizes frames to image_size, normalizes to [0, 1] (or ImageNet stats), and permutes to [C, T, H, W] for PyTorch 3D CNNs / VideoMAE.
      41     """
      42     n_frames = frames.shape[0]
      43     resized_frames = np.zeros((n_frames, image_size[0], image_size[1], frames.shape[3]), dtype=np.float32)
      44
      45     for t in range(n_frames):
      46         resized_frames[t] = cv2.resize(frames[t], image_size)
      47
      48     if mode == "speckle":
      49         resized_frames = compute_laser_speckle_contrast(resized_frames)
      50     else:
      51         if resized_frames.dtype == np.uint8:
      52             resized_frames = resized_frames.astype(np.float32) / 255.0
      53
      54     # Permute from [T, H, W, C] to [C, T, H, W]
      55     tensor_data = torch.from_numpy(resized_frames).permute(3, 0, 1, 2)
      56     return tensor_data

  ✓  WriteFile  window_builder.py → Accepted (+76, -0)

       1 import numpy as np
       2 import pandas as pd
       3 from typing import Dict, List, Tuple, Any
       4
       5 class MultimodalWindowBuilder:
       6     """
       7     Builds aligned temporal windows across modalities (video, EEG, fNIRS)
       8     using LSL timestamps and handling configurable per-modality time lags (e.g., HRF lag for fNIRS).
       9     """
      10     def __init__(self, window_sec: float = 4.0, stride_sec: float = 1.0, modality_lags_sec: Dict[str, float] = None):
      11         self.window_sec = window_sec
      12         self.stride_sec = stride_sec
      13         self.modality_lags_sec = modality_lags_sec or {"video": 0.0, "eeg": 0.0, "fnirs": 4.0}
      14
      15     def extract_windows_for_session(self, session_data: Dict[str, Any]) -> List[Dict[str, Any]]:
      16         """
      17         Extracts sliding windows from session recordings based on event markers or continuous aligned arrays.
      18         session_data contains:
      19         - X_video_aligned, X_eeg_raw, X_fnirs_aligned
      20         - frame_timestamps, eeg_timestamps, fnirs_timestamps
      21         - y_aligned (frame-level labels)
      22         """
      23         y_aligned = session_data.get("y_aligned")
      24         frame_timestamps = session_data.get("frame_timestamps")
      25
      26         if y_aligned is None or frame_timestamps is None:
      27             return []
      28
      29         n_frames = len(frame_timestamps)
      30         fps = 150.0  # Basler camera fps
      31         window_frames = int(self.window_sec * fps)
      32         stride_frames = int(self.stride_sec * fps)
      33
      34         windows = []
      35
      36         for start_idx in range(0, n_frames - window_frames + 1, stride_frames):
      37             end_idx = start_idx + window_frames
      38             t_start = frame_timestamps[start_idx]
      39             t_end = frame_timestamps[end_idx - 1]
      40
      41             # Majority vote or center label for the window
      42             window_labels = y_aligned[start_idx:end_idx]
      43             # Exclude 0=Rest if only interested in emotional clips, or keep if multi-class
      44             label = int(np.bincount(window_labels).argmax())
      45
      46             window_info = {
      47                 "subject_id": session_data.get("subject_id", "unknown"),
      48                 "session_id": session_data.get("session_id", "unknown"),
      49                 "t_start": t_start,
      50                 "t_end": t_end,
      51                 "label": label,
      52                 "video_indices": (start_idx, end_idx),
      53             }
      54
      55             # Map timestamps to EEG and fNIRS indices with respective lags
      56             eeg_ts = session_data.get("eeg_timestamps")
      57             if eeg_ts is not None and len(eeg_ts) > 0:
      58                 lag_eeg = self.modality_lags_sec.get("eeg", 0.0)
      59                 eeg_t_start = t_start + lag_eeg
      60                 eeg_t_end = t_end + lag_eeg
      61                 eeg_start_idx = np.searchsorted(eeg_ts, eeg_t_start, side='left')
      62                 eeg_end_idx = np.searchsorted(eeg_ts, eeg_t_end, side='right')
      63                 window_info["eeg_indices"] = (int(eeg_start_idx), int(eeg_end_idx))
      64
      65             fnirs_ts = session_data.get("fnirs_timestamps")
      66             if fnirs_ts is not None and len(fnirs_ts) > 0:
      67                 lag_fnirs = self.modality_lags_sec.get("fnirs", 4.0) # Default 4s HRF lag
      68                 fnirs_t_start = t_start + lag_fnirs
      69                 fnirs_t_end = t_end + lag_fnirs
      70                 fnirs_start_idx = np.searchsorted(fnirs_ts, fnirs_t_start, side='left')
      71                 fnirs_end_idx = np.searchsorted(fnirs_ts, fnirs_t_end, side='right')
      72                 window_info["fnirs_indices"] = (int(fnirs_start_idx), int(fnirs_end_idx))
      73
      74             windows.append(window_info)
      75
      76         return windows

  ✓  WriteFile  dataset.py → Accepted (+102, -0)

        1 import os
        2 import glob
        3 import numpy as np
        4 import torch
        5 from torch.utils.data import Dataset, DataLoader
        6 from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
        7 from typing import List, Dict, Any, Tuple
        8
        9 from .preprocessing import preprocess_eeg, preprocess_fnirs, zscore_normalize
       10 from .speckle_transforms import apply_video_transforms
       11
       12 class MultimodalDataset(Dataset):
       13     """
       14     PyTorch Dataset supporting multi-modal inputs (video/speckle, EEG, fNIRS)
       15     with memory-efficient loading and dynamic modality selection.
       16     """
       17     def __init__(self, sessions_data: List[Dict[str, Any]], windows: List[Dict[str, Any]], config: Dict[str, Any]):
       18         self.sessions_data = {s["session_id"]: s for s in sessions_data}
       19         self.windows = windows
       20         self.config = config
       21         self.active_modalities = config["data"]["active_modalities"]
       22         self.video_mode = config["data"].get("video_mode", "raw")
       23         self.image_size = tuple(config["data"].get("image_size", [224, 224]))
       24
       25     def __len__(self) -> int:
       26         return len(self.windows)
       27
       28     def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
       29         win = self.windows[idx]
       30         session_id = win["session_id"]
       31         session = self.sessions_data[session_id]
       32
       33         sample = {
       34             "label": torch.tensor(win["label"], dtype=torch.long)
       35         }
       36
       37         # 1. Video / Speckle Modality
       38         if "video" in self.active_modalities:
       39             v_start, v_end = win["video_indices"]
       40             # Check if memory mapped array or regular array
       41             video_raw = session["X_video_aligned"][v_start:v_end]
       42             video_tensor = apply_video_transforms(video_raw, mode=self.video_mode, image_size=self.image_size)
       43             sample["video"] = video_tensor # shape [C, T, H, W]
       44
       45         # 2. EEG Modality
       46         if "eeg" in self.active_modalities:
       47             eeg_indices = win.get("eeg_indices")
       48             eeg_raw = session["X_eeg_raw"]
       49             if eeg_indices is not None:
       50                 e_start, e_end = eeg_indices
       51                 eeg_chunk = eeg_raw[e_start:e_end]
       52                 # If chunk is empty or out of bounds, pad or slice safely
       53                 if len(eeg_chunk) == 0:
       54                     eeg_chunk = np.zeros((1000, eeg_raw.shape[1]), dtype=np.float32)
       55             else:
       56                 eeg_chunk = eeg_raw[:1000]
       57
       58             # Preprocess EEG (bandpass + active channels)
       59             active_channels = config_get(self.config, ["data", "preprocessing", "eeg_active_channels"], [0,1,2,3,4,5,7])
       60             eeg_processed = preprocess_eeg(eeg_chunk, fs=250.0, active_channels=active_channels)
       61             eeg_processed = zscore_normalize(eeg_processed)
       62             # Permute to [C, T] for PyTorch 1D CNNs
       63             sample["eeg"] = torch.from_numpy(eeg_processed).float().T
       64
       65         # 3. fNIRS Modality
       66         if "fnirs" in self.active_modalities:
       67             fnirs_indices = win.get("fnirs_indices")
       68             fnirs_raw = session["X_fnirs_aligned"]
       69             if fnirs_indices is not None:
       70                 f_start, f_end = fnirs_indices
       71                 fnirs_chunk = fnirs_raw[f_start:f_end]
       72                 if len(fnirs_chunk) == 0:
       73                     fnirs_chunk = np.zeros((40, fnirs_raw.shape[1]), dtype=np.float32)
       74             else:
       75                 fnirs_chunk = fnirs_raw[:40]
       76
       77             fnirs_processed = preprocess_fnirs(fnirs_chunk, fs=10.17)
       78             fnirs_processed = zscore_normalize(fnirs_processed)
       79             sample["fnirs"] = torch.from_numpy(fnirs_processed).float().T
       80
       81         return sample
       82
       83 def config_get(d, keys, default=None):
       84     for k in keys:
       85         if isinstance(d, dict) and k in d:
       86             d = d[k]
       87         else:
       88             return default
       89     return d
       90
       91 def get_train_val_loaders(sessions_data: List[Dict[str, Any]], windows: List[Dict[str, Any]], config: Dict[str, Any], val_subject_id: str) -> Tuple[DataLoader, DataLoader]:
       92     train_windows = [w for w in windows if w["subject_id"] != val_subject_id]
       93     val_windows = [w for w in windows if w["subject_id"] == val_subject_id]
       94
       95     train_dataset = MultimodalDataset(sessions_data, train_windows, config)
       96     val_dataset = MultimodalDataset(sessions_data, val_windows, config)
       97
       98     batch_size = config["training"]["batch_size"]
       99     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
      100     val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
      101
      102     return train_loader, val_loader

  ✓  WriteFile  __init__.py → Accepted (+5, -0)

      1 from .multimodal_classifier import MultimodalEmotionClassifier
      2 from .fusion.cross_modal_attention import CrossModalAttentionFusion
      3 from .backbones.video_encoder import VideoEncoder
      4 from .backbones.eeg_encoder import EEGEncoder
      5 from .backbones.fnirs_encoder import FNIRSEncoder

  ✓  WriteFile  __init__.py → Accepted (+3, -0)

      1 from .video_encoder import VideoEncoder
      2 from .eeg_encoder import EEGEncoder
      3 from .fnirs_encoder import FNIRSEncoder

  ✓  WriteFile  video_encoder.py → Accepted (+61, -0)

       1 import torch
       2 import torch.nn as nn
       3 import timm
       4
       5 class VideoEncoder(nn.Module):
       6     """
       7     Video / Speckle encoder using 3D ResNet or 2D CNN + Temporal Attention / VideoMAE wrapper.
       8     Input: [B, C, T, H, W]
       9     Output: [B, hidden_dim]
      10     """
      11     def __init__(self, output_dim: int = 256, backbone: str = "resnet3d_18", pretrained: bool = True):
      12         super().__init__()
      13         self.backbone_type = backbone
      14
      15         if backbone == "resnet3d_18":
      16             # Using 3D ResNet from timm or torchvision, or a lightweight 3D CNN baseline
      17             try:
      18                 import torchvision.models.video as models_video
      19                 self.net = models_video.r3d_18(pretrained=pretrained)
      20                 # Replace final FC
      21                 in_features = self.net.fc.in_features
      22                 self.net.fc = nn.Identity()
      23                 self.proj = nn.Linear(in_features, output_dim)
      24             except Exception:
      25                 # Fallback simple 3D CNN
      26                 self.net = nn.Sequential(
      27                     nn.Conv3d(3, 32, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3)),
      28                     nn.BatchNorm3d(32),
      29                     nn.ReLU(),
      30                     nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
      31                     nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
      32                     nn.BatchNorm3d(64),
      33                     nn.ReLU(),
      34                     nn.AdaptiveAvgPool3d((1, 1, 1)),
      35                     nn.Flatten()
      36                 )
      37                 self.proj = nn.Linear(64, output_dim)
      38         else:
      39             # 2D CNN per frame + temporal mean pooling / attention
      40             self.encoder2d = timm.create_model("resnet18", pretrained=pretrained, num_classes=0)
      41             in_features = self.encoder2d.num_features
      42             self.proj = nn.Linear(in_features, output_dim)
      43             self.net = None
      44
      45     def forward(self, x: torch.Tensor) -> torch.Tensor:
      46         """
      47         x shape: [B, C, T, H, W]
      48         """
      49         if self.net is not None and self.backbone_type == "resnet3d_18":
      50             features = self.net(x)
      51             out = self.proj(features)
      52         else:
      53             b, c, t, h, w = x.shape
      54             # Reshape to [B * T, C, H, W]
      55             x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
      56             feat_2d = self.encoder2d(x_2d) # [B * T, feat_dim]
      57             feat_2d = feat_2d.reshape(b, t, -1)
      58             # Temporal mean pooling
      59             feat_temporal = feat_2d.mean(dim=1) # [B, feat_dim]
      60             out = self.proj(feat_temporal)
      61         return out

  ✓  WriteFile  eeg_encoder.py → Accepted (+41, -0)

       1 import torch
       2 import torch.nn as nn
       3
       4 class EEGEncoder(nn.Module):
       5     """
       6     Multi-scale 1D-CNN + Transformer encoder for EEG time-series signals.
       7     Input: [B, C_eeg, T_eeg] (e.g., [B, 7, 1000])
       8     Output: [B, output_dim]
       9     """
      10     def __init__(self, in_channels: int = 7, output_dim: int = 256, d_model: int = 128, n_heads: int = 4, n_layers: int = 2):
      11         super().__init__()
      12         # Multi-scale 1D convolutions
      13         self.conv1 = nn.Conv1d(in_channels, d_model // 2, kernel_size=15, stride=2, padding=7)
      14         self.conv2 = nn.Conv1d(in_channels, d_model // 2, kernel_size=31, stride=2, padding=15)
      15         self.bn = nn.BatchNorm1d(d_model)
      16         self.relu = nn.ReLU()
      17         self.maxpool = nn.MaxPool1d(kernel_size=2, stride=2)
      18
      19         encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, batch_first=True)
      20         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
      21
      22         self.proj = nn.Linear(d_model, output_dim)
      23
      24     def forward(self, x: torch.Tensor) -> torch.Tensor:
      25         """
      26         x shape: [B, C, T]
      27         """
      28         out1 = self.conv1(x)
      29         out2 = self.conv2(x)
      30         out = torch.cat([out1, out2], dim=1) # [B, d_model, T_reduced]
      31         out = self.bn(out)
      32         out = self.relu(out)
      33         out = self.maxpool(out)
      34
      35         # Transformer expects [B, T, D]
      36         out = out.permute(0, 2, 1)
      37         out = self.transformer(out)
      38
      39         # Global average pooling across time
      40         out = out.mean(dim=1)
      41         return self.proj(out)

  ✓  WriteFile  fnirs_encoder.py → Accepted (+34, -0)

       1 import torch
       2 import torch.nn as nn
       3
       4 class FNIRSEncoder(nn.Module):
       5     """
       6     Temporal Transformer / 1D CNN encoder for fNIRS hemodynamic sequences.
       7     Input: [B, C_fnirs, T_fnirs] (e.g., [B, 16, 40])
       8     Output: [B, output_dim]
       9     """
      10     def __init__(self, in_channels: int = 16, output_dim: int = 256, d_model: int = 128, n_heads: int = 4, n_layers: int = 2):
      11         super().__init__()
      12         self.conv = nn.Conv1d(in_channels, d_model, kernel_size=3, stride=1, padding=1)
      13         self.bn = nn.BatchNorm1d(d_model)
      14         self.relu = nn.ReLU()
      15
      16         encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, batch_first=True)
      17         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
      18
      19         self.proj = nn.Linear(d_model, output_dim)
      20
      21     def forward(self, x: torch.Tensor) -> torch.Tensor:
      22         """
      23         x shape: [B, C, T]
      24         """
      25         out = self.conv(x)
      26         out = self.bn(out)
      27         out = self.relu(out)
      28
      29         # Transformer expects [B, T, D]
      30         out = out.permute(0, 2, 1)
      31         out = self.transformer(out)
      32
      33         out = out.mean(dim=1)
      34         return self.proj(out)

  ✓  WriteFile  __init__.py → Accepted (+1, -0)

      1 from .cross_modal_attention import CrossModalAttentionFusion

  ✓  WriteFile  cross_modal_attention.py → Accepted (+65, -0)

       1 import torch
       2 import torch.nn as nn
       3 import random
       4 from typing import Dict, List
       5
       6 class CrossModalAttentionFusion(nn.Module):
       7     """
       8     Cross-Modal Attention Fusion module with learnable modality embeddings
       9     and Modality Dropout for robustness during training.
      10     """
      11     def __init__(self, hidden_dim: int = 256, active_modalities: List[str] = None, n_heads: int = 8, n_layers: int = 2, modality_dropout_prob: float = 0.15):
      12         super().__init__()
      13         self.active_modalities = active_modalities or ["video", "eeg", "fnirs"]
      14         self.hidden_dim = hidden_dim
      15         self.modality_dropout_prob = modality_dropout_prob
      16
      17         # Learnable modality embeddings for identification
      18         self.modality_embeddings = nn.ParameterDict({
      19             mod: nn.Parameter(torch.randn(1, 1, hidden_dim)) for mod in self.active_modalities
      20         })
      21
      22         encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 4, batch_first=True)
      23         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
      24
      25         self.layer_norm = nn.LayerNorm(hidden_dim)
      26
      27     def forward(self, modality_features: Dict[str, torch.Tensor], training: bool = True) -> torch.Tensor:
      28         """
      29         modality_features: dict mapping modality name -> tensor of shape [B, hidden_dim]
      30         Returns fused representation tensor of shape [B, hidden_dim]
      31         """
      32         batch_size = next(iter(modality_features.values())).shape[0]
      33         tokens = []
      34
      35         # Modality Dropout during training: randomly zero out or drop modalities
      36         dropped_modalities = set()
      37         if training and self.modality_dropout_prob > 0.0:
      38             for mod in list(modality_features.keys()):
      39                 if random.random() < self.modality_dropout_prob:
      40                     dropped_modalities.add(mod)
      41
      42         for mod, feat in modality_features.items():
      43             if mod in dropped_modalities and len(modality_features) - len(dropped_modalities) > 0:
      44                 continue # Skip dropped modality
      45
      46             # Reshape feat to [B, 1, hidden_dim] and add modality embedding
      47             feat_expanded = feat.unsqueeze(1)
      48             if mod in self.modality_embeddings:
      49                 feat_expanded = feat_expanded + self.modality_embeddings[mod]
      50             tokens.append(feat_expanded)
      51
      52         if not tokens:
      53             # Fallback if all modalities dropped: use zeros
      54             return torch.zeros(batch_size, self.hidden_dim, device=next(iter(modality_features.values())).device)
      55
      56         # Concatenate tokens along sequence dimension: [B, N_modalities, hidden_dim]
      57         x = torch.cat(tokens, dim=1)
      58         x = self.layer_norm(x)
      59
      60         # Apply transformer cross-modal attention
      61         x = self.transformer(x)
      62
      63         # Global average pooling over modalities
      64         fused = x.mean(dim=1)
      65         return fused

  ✓  WriteFile  multimodal_classifier.py → Accepted (+85, -0)

       1 import torch
       2 import torch.nn as nn
       3 from typing import Dict, Any
       4
       5 from .backbones.video_encoder import VideoEncoder
       6 from .backbones.eeg_encoder import EEGEncoder
       7 from .backbones.fnirs_encoder import FNIRSEncoder
       8 from .fusion.cross_modal_attention import CrossModalAttentionFusion
       9
      10 class MultimodalEmotionClassifier(nn.Module):
      11     """
      12     Top-level nn.Module dynamically instantiating only enabled modalities from config
      13     and fusing them via Cross-Modal Attention.
      14     """
      15     def __init__(self, config: Dict[str, Any]):
      16         super().__init__()
      17         self.config = config
      18         self.active_modalities = config["data"]["active_modalities"]
      19         hidden_dim = config["model"].get("hidden_dim", 256)
      20         num_classes = config["model"].get("num_classes", 4)
      21         dropout_prob = config["model"].get("dropout", 0.3)
      22
      23         self.encoders = nn.ModuleDict()
      24
      25         if "video" in self.active_modalities:
      26             v_cfg = config["model"].get("video_encoder", {})
      27             self.encoders["video"] = VideoEncoder(
      28                 output_dim=hidden_dim,
      29                 backbone=v_cfg.get("backbone", "resnet3d_18"),
      30                 pretrained=v_cfg.get("pretrained", True)
      31             )
      32
      33         if "eeg" in self.active_modalities:
      34             e_cfg = config["model"].get("eeg_encoder", {})
      35             self.encoders["eeg"] = EEGEncoder(
      36                 in_channels=e_cfg.get("in_channels", 7),
      37                 output_dim=hidden_dim,
      38                 d_model=e_cfg.get("d_model", 128),
      39                 n_heads=e_cfg.get("n_heads", 4),
      40                 n_layers=e_cfg.get("n_layers", 2)
      41             )
      42
      43         if "fnirs" in self.active_modalities:
      44             f_cfg = config["model"].get("fnirs_encoder", {})
      45             self.encoders["fnirs"] = FNIRSEncoder(
      46                 in_channels=f_cfg.get("in_channels", 16),
      47                 output_dim=hidden_dim,
      48                 d_model=f_cfg.get("d_model", 128),
      49                 n_heads=f_cfg.get("n_heads", 4),
      50                 n_layers=f_cfg.get("n_layers", 2)
      51             )
      52
      53         f_cfg = config["model"].get("fusion", {})
      54         mod_dropout = config["model"].get("modality_dropout_prob", 0.15)
      55         self.fusion = CrossModalAttentionFusion(
      56             hidden_dim=hidden_dim,
      57             active_modalities=self.active_modalities,
      58             n_heads=f_cfg.get("n_heads", 8),
      59             n_layers=f_cfg.get("n_layers", 2),
      60             modality_dropout_prob=mod_dropout
      61         )
      62
      63         self.classifier = nn.Sequential(
      64             nn.Dropout(dropout_prob),
      65             nn.Linear(hidden_dim, hidden_dim // 2),
      66             nn.ReLU(),
      67             nn.Dropout(dropout_prob),
      68             nn.Linear(hidden_dim // 2, num_classes)
      69         )
      70
      71     def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
      72         """
      73         batch dictionary containing tensors for active modalities.
      74         """
      75         features = {}
      76         for mod in self.active_modalities:
      77             if mod in batch and mod in self.encoders:
      78                 features[mod] = self.encoders[mod](batch[mod])
      79
      80         # Fuse features via cross-modal attention
      81         fused = self.fusion(features, training=self.training)
      82
      83         # Classification logits
      84         logits = self.classifier(fused)
      85         return logits

  ✓  WriteFile  __init__.py → Accepted (+2, -0)

      1 from .metrics import compute_metrics, print_evaluation_report
      2 from .data_quality_audit import run_data_audit_report

  ✓  WriteFile  metrics.py → Accepted (+26, -0)

       1 import numpy as np
       2 from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, classification_report
       3 from typing import Dict, Any
       4
       5 def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
       6     """
       7     Compute Balanced Accuracy, Macro-F1, Confusion Matrix, and detailed classification report.
       8     """
       9     balanced_acc = balanced_accuracy_score(y_true, y_pred)
      10     macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
      11     conf_matrix = confusion_matrix(y_true, y_pred).tolist()
      12
      13     metrics = {
      14         "balanced_accuracy": float(balanced_acc),
      15         "macro_f1": float(macro_f1),
      16         "confusion_matrix": conf_matrix,
      17     }
      18     return metrics
      19
      20 def print_evaluation_report(y_true: np.ndarray, y_pred: np.ndarray, target_names: list = None) -> str:
      21     """
      22     Print classification report string.
      23     """
      24     target_names = target_names or ["Rest", "Positive", "Neutral", "Disgust"]
      25     report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
      26     return report

  ✓  WriteFile  data_quality_audit.py → Accepted (+58, -0)

       1 import os
       2 import glob
       3 import json
       4 import numpy as np
       5 import pandas as pd
       6 from typing import Dict, Any
       7
       8 def run_data_audit_report(config: Dict[str, Any]) -> Dict[str, Any]:
       9     """
      10     Performs pre-training data quality audit:
      11     - Checks for existence of session files.
      12     - Evaluates timestamp synchronization jitter across LSL streams.
      13     - Computes basic SNR estimates and summary statistics.
      14     """
      15     audit_cfg = config.get("audit", config.get("data", {}))
      16     base_dir = audit_cfg.get("base_output_dir", "./Experiments")
      17
      18     session_dirs = glob.glob(os.path.join(base_dir, "*_*"))
      19     audit_results = {
      20         "total_sessions_found": len(session_dirs),
      21         "sessions": [],
      22         "overall_status": "PASSED"
      23     }
      24
      25     for s_dir in session_dirs:
      26         if not os.path.isdir(s_dir):
      27             continue
      28
      29         session_id = os.path.basename(s_dir)
      30         session_info = {"session_id": session_id, "status": "OK", "issues": []}
      31
      32         # Check required files
      33         req_files = ["frame_timestamps.npy", "y_aligned.npy"]
      34         for rf in req_files:
      35             if not os.path.exists(os.path.join(s_dir, rf)):
      36                 session_info["issues"].append(f"Missing {rf}")
      37                 session_info["status"] = "WARNING"
      38
      39         # Check timestamp sync jitter if available
      40         ts_path = os.path.join(s_dir, "frame_timestamps.npy")
      41         if os.path.exists(ts_path):
      42             ts = np.load(ts_path)
      43             if len(ts) > 1:
      44                 diffs = np.diff(ts)
      45                 jitter = np.std(diffs) * 1000.0 # in ms
      46                 session_info["frame_timestamp_jitter_ms"] = float(jitter)
      47                 if jitter > audit_cfg.get("sync_jitter_threshold_ms", 15.0):
      48                     session_info["issues"].append(f"High frame timestamp jitter: {jitter:.2f} ms")
      49
      50         audit_results["sessions"].append(session_info)
      51
      52     report_path = audit_cfg.get("output_report_path", "./outputs/data_audit_report.json")
      53     os.makedirs(os.path.dirname(report_path), exist_ok=True)
      54     with open(report_path, "w") as f:
      55         json.dump(audit_results, f, indent=2)
      56
      57     print(f"Data audit report saved to {report_path}")
      58     return audit_results


✕ [API Error: You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor
  your current usage, head to: https://aistudio.google.com/rate-limit.
  * Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 250000, model: gemini-3.5-flash-lite, description: Generate content input
  tokens per minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.
  Please retry in 48.68046667s.
  Suggested retry after 48s.]
  Please wait and try again later. To increase your limits, request a quota increase through AI Studio, or switch to another /auth method


ℹ This request failed. Press F12 for diagnostics, or run /settings and change "Error Verbosity" to full for full details.

 > /model


 > Continue implementing SPEC.md. Expand src/evaluation/data_quality_audit.py to include EEG/fNIRS SNR checks, event-locked HRF block averaging (0-12s post-stimulus), and subject-wise baseline
   separability (Logistic Regression / Random Forest). Do not read any files inside recordings/ or Experiments/.


  ✓  WriteFile  data_quality_audit.py → Accepted (+247, -28)

        3   import json
        4   import numpy as np
        5   import pandas as pd
        6 - from typing import Dict, Any
        6 + import scipy.signal as signal
        7 + from sklearn.linear_model import LogisticRegression
        8 + from sklearn.ensemble import RandomForestClassifier
        9 + from sklearn.model_selection import StratifiedKFold, cross_val_score
       10 + from sklearn.metrics import balanced_accuracy_score, f1_score
       11 + from typing import Dict, Any, List, Tuple
       12
       13 + def check_sync_jitter(timestamps: np.ndarray, expected_fps: float = None) -> float:
       14 +     """
       15 +     Computes timestamp jitter (standard deviation of inter-sample intervals in milliseconds).
       16 +     """
       17 +     if len(timestamps) < 2:
       18 +         return 0.0
       19 +     dt = np.diff(timestamps)
       20 +     jitter_ms = float(np.std(dt) * 1000.0)
       21 +     return jitter_ms
       22 +
       23 + def compute_eeg_snr(eeg_data: np.ndarray, fs: float = 250.0) -> Dict[str, float]:
       24 +     """
       25 +     Computes SNR for EEG channels.
       26 +     Signal band: 1-45 Hz.
       27 +     Noise: High frequency (>50 Hz) and line noise harmonics.
       28 +     Returns channel-wise and average SNR in dB.
       29 +     """
       30 +     n_samples, n_channels = eeg_data.shape
       31 +     snr_per_channel = {}
       32 +
       33 +     for ch in range(n_channels):
       34 +         ch_signal = eeg_data[:, ch]
       35 +         freqs, psd = signal.welch(ch_signal, fs=fs, nperseg=min(n_samples, int(fs * 2)))
       36 +
       37 +         # Signal power in [1, 45] Hz
       38 +         sig_mask = (freqs >= 1.0) & (freqs <= 45.0)
       39 +         sig_power = np.trapz(psd[sig_mask], freqs[sig_mask]) if np.any(sig_mask) else 1e-12
       40 +
       41 +         # Noise power in [48, 52] Hz (line noise) + [55, 100] Hz
       42 +         noise_mask = ((freqs >= 48.0) & (freqs <= 52.0)) | ((freqs >= 55.0) & (freqs <= 100.0))
       43 +         noise_power = np.trapz(psd[noise_mask], freqs[noise_mask]) if np.any(noise_mask) else 1e-12
       44 +
       45 +         snr_db = 10.0 * np.log10(max(sig_power, 1e-12) / max(noise_power, 1e-12))
       46 +         snr_per_channel[f"ch_{ch}"] = float(snr_db)
       47 +
       48 +     mean_snr = float(np.mean(list(snr_per_channel.values()))) if snr_per_channel else 0.0
       49 +     return {"mean_snr_db": mean_snr, "channel_snr_db": snr_per_channel}
       50 +
       51 + def compute_fnirs_snr(fnirs_data: np.ndarray, fs: float = 10.17) -> Dict[str, float]:
       52 +     """
       53 +     Computes SNR for fNIRS channels.
       54 +     Hemodynamic signal band: 0.01 - 0.2 Hz.
       55 +     High-frequency noise band: > 0.5 Hz (excluding cardiac if desired, or high frequency instrument noise).
       56 +     Also calculates Coefficient of Variation (CV = std / mean * 100%).
       57 +     """
       58 +     n_samples, n_channels = fnirs_data.shape
       59 +     snr_per_channel = {}
       60 +     cv_per_channel = {}
       61 +
       62 +     for ch in range(n_channels):
       63 +         sig = fnirs_data[:, ch]
       64 +         mean_val = np.abs(np.mean(sig))
       65 +         std_val = np.std(sig)
       66 +         cv = (std_val / (mean_val + 1e-8)) * 100.0
       67 +         cv_per_channel[f"ch_{ch}"] = float(cv)
       68 +
       69 +         freqs, psd = signal.welch(sig, fs=fs, nperseg=min(n_samples, int(fs * 10)))
       70 +         sig_mask = (freqs >= 0.01) & (freqs <= 0.20)
       71 +         noise_mask = (freqs > 0.5)
       72 +
       73 +         sig_power = np.trapz(psd[sig_mask], freqs[sig_mask]) if np.any(sig_mask) else 1e-12
       74 +         noise_power = np.trapz(psd[noise_mask], freqs[noise_mask]) if np.any(noise_mask) else 1e-12
       75 +
       76 +         snr_db = 10.0 * np.log10(max(sig_power, 1e-12) / max(noise_power, 1e-12))
       77 +         snr_per_channel[f"ch_{ch}"] = float(snr_db)
       78 +
       79 +     mean_snr = float(np.mean(list(snr_per_channel.values()))) if snr_per_channel else 0.0
       80 +     mean_cv = float(np.mean(list(cv_per_channel.values()))) if cv_per_channel else 0.0
       81 +
       82 +     return {"mean_snr_db": mean_snr, "mean_cv_percent": mean_cv, "channel_snr_db": snr_per_channel}
       83 +
       84 + def compute_event_locked_hrf(fnirs_data: np.ndarray, fnirs_timestamps: np.ndarray,
       85 +                              event_markers: pd.DataFrame, pre_stim_sec: float = 2.0,
       86 +                              post_stim_sec: float = 12.0) -> Dict[str, Any]:
       87 +     """
       88 +     Extracts event-locked HRF epochs (0 to 12s post-stimulus with -2 to 0s baseline correction)
       89 +     per emotion condition (Positive, Neutral, Disgust).
       90 +     """
       91 +     hrf_results = {}
       92 +     if "emotion_name" not in event_markers.columns or "lsl_timestamp" not in event_markers.columns:
       93 +         return hrf_results
       94 +
       95 +     emotions = event_markers["emotion_name"].unique()
       96 +     for emo in emotions:
       97 +         if str(emo).lower() in ["rest", "baseline", "none", "nan"]:
       98 +             continue
       99 +
      100 +         emo_events = event_markers[event_markers["emotion_name"] == emo]
      101 +         epochs = []
      102 +
      103 +         for _, row in emo_events.iterrows():
      104 +             t_event = row["lsl_timestamp"]
      105 +             t_start = t_event - pre_stim_sec
      106 +             t_end = t_event + post_stim_sec
      107 +
      108 +             idx_start = np.searchsorted(fnirs_timestamps, t_start, side='left')
      109 +             idx_zero = np.searchsorted(fnirs_timestamps, t_event, side='left')
      110 +             idx_end = np.searchsorted(fnirs_timestamps, t_end, side='right')
      111 +
      112 +             if idx_start < 0 or idx_end > len(fnirs_data) or idx_start >= idx_zero or idx_zero >= idx_end:
      113 +                 continue
      114 +
      115 +             epoch = fnirs_data[idx_start:idx_end]
      116 +             baseline_len = idx_zero - idx_start
      117 +             baseline = np.mean(epoch[:baseline_len], axis=0, keepdims=True)
      118 +             epoch_corrected = epoch - baseline
      119 +             epochs.append(epoch_corrected)
      120 +
      121 +         if epochs:
      122 +             # Resample or align to common length if small differences
      123 +             min_len = min(len(ep) for ep in epochs)
      124 +             stacked = np.array([ep[:min_len] for ep in epochs]) # [N_epochs, min_len, N_channels]
      125 +             mean_hrf = np.mean(stacked, axis=0) # [min_len, N_channels]
      126 +             hrf_results[str(emo)] = {
      127 +                 "n_epochs": len(epochs),
      128 +                 "peak_amplitude": float(np.max(np.abs(mean_hrf))),
      129 +                 "mean_curve_shape": list(mean_hrf.shape)
      130 +             }
      131 +
      132 +     return hrf_results
      133 +
      134 + def evaluate_baseline_separability(features: np.ndarray, labels: np.ndarray, cv_folds: int = 5) -> Dict[str, float]:
      135 +     """
      136 +     Evaluates linear and non-linear baseline separability using
      137 +     Logistic Regression and Random Forest with cross-validation.
      138 +     """
      139 +     if len(features) < cv_folds * 2 or len(np.unique(labels)) < 2:
      140 +         return {
      141 +             "logistic_regression_acc": 0.0,
      142 +             "logistic_regression_f1": 0.0,
      143 +             "random_forest_acc": 0.0,
      144 +             "random_forest_f1": 0.0
      145 +         }
      146 +
      147 +     skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
      148 +
      149 +     # 1. Logistic Regression
      150 +     lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
      151 +     lr_acc_scores = cross_val_score(lr, features, labels, cv=skf, scoring='balanced_accuracy')
      152 +     lr_f1_scores = cross_val_score(lr, features, labels, cv=skf, scoring='f1_macro')
      153 +
      154 +     # 2. Random Forest
      155 +     rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)

  ✓  WriteFile  __init__.py → Accepted (+2, -0)

      1 from .trainer import MultimodalTrainer
      2 from .utils import set_seed, save_checkpoint, load_checkpoint

  ✓  WriteFile  utils.py → Accepted (+34, -0)

       1 import os
       2 import random
       3 import numpy as np
       4 import torch
       5 from typing import Dict, Any, Optional
       6
       7 def set_seed(seed: int = 42):
       8     """
       9     Set seeds across python random, numpy, and torch for strict reproducibility.
      10     """
      11     random.seed(seed)
      12     np.random.seed(seed)
      13     torch.manual_seed(seed)
      14     if torch.cuda.is_available():
      15         torch.cuda.manual_seed_all(seed)
      16         torch.backends.cudnn.deterministic = True
      17         torch.backends.cudnn.benchmark = False
      18
      19 def save_checkpoint(state: Dict[str, Any], filepath: str):
      20     """
      21     Saves model and optimizer state dictionary.
      22     """
      23     os.makedirs(os.path.dirname(filepath), exist_ok=True)
      24     torch.save(state, filepath)
      25
      26 def load_checkpoint(filepath: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None, device: str = "cpu") -> Dict[str, Any]:
      27     """
      28     Loads checkpoint into model and optimizer.
      29     """
      30     checkpoint = torch.load(filepath, map_location=device)
      31     model.load_state_dict(checkpoint["model_state_dict"])
      32     if optimizer is not None and "optimizer_state_dict" in checkpoint:
      33         optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
      34     return checkpoint


✕ [API Error: You have exhausted your daily quota on this model.]
  Please wait and try again later. To increase your limits, request a quota increase through AI Studio, or switch to another /auth method


ℹ This request failed. Press F12 for diagnostics, or run /settings and change "Error Verbosity" to full for full details.

 > /model


 > /compress

✦ Chat history compressed from 49645 to 10982 tokens.

 > Continue implementing the remaining files in SPEC.md


  Implementing Training and Scripts: Implementing training infrastructure and scripts.

  ✓  ReadFile  SPEC.md
  ✓  WriteFile  trainer.py → Accepted (+145, -0)

        1 import os
        2 import time
        3 import torch
        4 import torch.nn as nn
        5 import torch.optim as optim
        6 from torch.cuda.amp import GradScaler, autocast
        7 from torch.utils.data import DataLoader
        8 from typing import Dict, Any, Optional, List
        9 from tqdm import tqdm
       10 import numpy as np
       11
       12 from src.evaluation.metrics import compute_classification_metrics
       13
       14 class MultimodalTrainer:
       15     def __init__(
       16         self,
       17         model: nn.Module,
       18         config: Dict[str, Any],
       19         train_loader: DataLoader,
       20         val_loader: DataLoader,
       21         device: torch.device,
       22         class_weights: Optional[torch.Tensor] = None
       23     ):
       24         self.model = model.to(device)
       25         self.config = config
       26         self.train_loader = train_loader
       27         self.val_loader = val_loader
       28         self.device = device
       29
       30         # Training Hyperparameters
       31         self.lr = config.get("training", {}).get("learning_rate", 1e-4)
       32         self.weight_decay = config.get("training", {}).get("weight_decay", 1e-5)
       33         self.epochs = config.get("training", {}).get("epochs", 50)
       34         self.grad_accum_steps = config.get("training", {}).get("grad_accum_steps", 1)
       35         self.use_amp = config.get("training", {}).get("use_amp", True)
       36         self.early_stopping_patience = config.get("training", {}).get("patience", 10)
       37
       38         # Loss and Optimizer
       39         self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
       40         self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
       41         self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs)
       42
       43         self.scaler = GradScaler(enabled=self.use_amp)
       44
       45         self.best_val_f1 = 0.0
       46         self.patience_counter = 0
       47         self.output_dir = config.get("training", {}).get("output_dir", "./outputs")
       48         os.makedirs(self.output_dir, exist_ok=True)
       49
       50     def train_epoch(self, epoch: int) -> Dict[str, float]:
       51         self.model.train()
       52         total_loss = 0.0
       53         all_preds = []
       54         all_labels = []
       55
       56         pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Train]")
       57         self.optimizer.zero_grad()
       58
       59         for i, batch in enumerate(pbar):
       60             # Move batch to device
       61             inputs = {k: v.to(self.device) for k, v in batch.items() if k != "label"}
       62             labels = batch["label"].to(self.device)
       63
       64             with autocast(enabled=self.use_amp):
       65                 outputs = self.model(inputs)
       66                 loss = self.criterion(outputs, labels)
       67                 loss = loss / self.grad_accum_steps
       68
       69             self.scaler.scale(loss).backward()
       70
       71             if (i + 1) % self.grad_accum_steps == 0:
       72                 self.scaler.step(self.optimizer)
       73                 self.scaler.update()
       74                 self.optimizer.zero_grad()
       75
       76             total_loss += loss.item() * self.grad_accum_steps
       77
       78             preds = torch.argmax(outputs, dim=1)
       79             all_preds.extend(preds.cpu().numpy())
       80             all_labels.extend(labels.cpu().numpy())
       81
       82             pbar.set_postfix({"loss": total_loss / (i + 1)})
       83
       84         metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
       85         metrics["loss"] = total_loss / len(self.train_loader)
       86         return metrics
       87
       88     @torch.no_grad()
       89     def validate(self) -> Dict[str, float]:
       90         self.model.eval()
       91         total_loss = 0.0
       92         all_preds = []
       93         all_labels = []
       94
       95         pbar = tqdm(self.val_loader, desc="[Validation]")
       96         for i, batch in enumerate(pbar):
       97             inputs = {k: v.to(self.device) for k, v in batch.items() if k != "label"}
       98             labels = batch["label"].to(self.device)
       99
      100             with autocast(enabled=self.use_amp):
      101                 outputs = self.model(inputs)
      102                 loss = self.criterion(outputs, labels)
      103
      104             total_loss += loss.item()
      105             preds = torch.argmax(outputs, dim=1)
      106             all_preds.extend(preds.cpu().numpy())
      107             all_labels.extend(labels.cpu().numpy())
      108
      109             pbar.set_postfix({"loss": total_loss / (i + 1)})
      110
      111         metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
      112         metrics["loss"] = total_loss / len(self.val_loader)
      113         return metrics
      114
      115     def fit(self):
      116         print(f"Starting training for {self.epochs} epochs on {self.device}...")
      117
      118         for epoch in range(self.epochs):
      119             train_metrics = self.train_epoch(epoch)
      120             val_metrics = self.validate()
      121
      122             self.scheduler.step()
      123
      124             print(f"Epoch {epoch+1}: Train Loss: {train_metrics['loss']:.4f}, Val Loss: {val_metrics['loss']:.4f}, Val Macro-F1: {val_metrics['macro_f1']:.4f}, Val Bal-Acc:
          {val_metrics['balanced_accuracy']:.4f}")
      125
      126             # Save best model
      127             if val_metrics["macro_f1"] > self.best_val_f1:
      128                 self.best_val_f1 = val_metrics["macro_f1"]
      129                 self.patience_counter = 0
      130                 torch.save({
      131                     'epoch': epoch,
      132                     'model_state_dict': self.model.state_dict(),
      133                     'optimizer_state_dict': self.optimizer.state_dict(),
      134                     'val_f1': self.best_val_f1,
      135                     'config': self.config
      136                 }, os.path.join(self.output_dir, "best_model.pt"))
      137                 print(f"--> Saved new best model with Val Macro-F1: {self.best_val_f1:.4f}")
      138             else:
      139                 self.patience_counter += 1
      140
      141             if self.patience_counter >= self.early_stopping_patience:
      142                 print(f"Early stopping triggered after {epoch+1} epochs.")
      143                 break
      144
      145         print("Training complete.")

  ✓  WriteFile  predictor.py → Accepted (+68, -0)

       1 import torch
       2 import torch.nn as nn
       3 from typing import Dict, Any, List, Optional, Union
       4 import numpy as np
       5
       6 from src.models.multimodal_classifier import MultimodalClassifier
       7
       8 class MultimodalPredictor:
       9     def __init__(self, checkpoint_path: str, device: str = "cpu"):
      10         self.device = torch.device(device)
      11
      12         # Load checkpoint
      13         checkpoint = torch.load(checkpoint_path, map_location=self.device)
      14         self.config = checkpoint["config"]
      15
      16         # Instantiate model from config
      17         self.model = MultimodalClassifier(self.config)
      18         self.model.load_state_dict(checkpoint["model_state_dict"])
      19         self.model.to(self.device)
      20         self.model.eval()
      21
      22         self.class_names = ["Rest", "Positive", "Neutral", "Disgust"]
      23
      24     @torch.no_grad()
      25     def predict(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, Any]:
      26         """
      27         Runs inference on a single multimodal window.
      28         Inputs: Dict of tensors for each active modality.
      29         """
      30         # Move inputs to device
      31         inputs = {k: v.to(self.device) for k, v in inputs.items()}
      32
      33         # Add batch dimension if missing
      34         for k in inputs:
      35             if inputs[k].ndim == (3 if k == 'eeg' or k == 'fnirs' else 4): # [T, C, H, W] or [T, C]
      36                 inputs[k] = inputs[k].unsqueeze(0)
      37
      38         outputs = self.model(inputs)
      39         probs = torch.softmax(outputs, dim=1)
      40         pred_idx = torch.argmax(probs, dim=1).item()
      41
      42         return {
      43             "prediction": self.class_names[pred_idx],
      44             "prediction_id": pred_idx,
      45             "probabilities": probs.squeeze(0).cpu().numpy().tolist(),
      46             "confidence": probs[0, pred_idx].item()
      47         }
      48
      49     @torch.no_grad()
      50     def predict_batch(self, batch_inputs: Dict[str, torch.Tensor]) -> List[Dict[str, Any]]:
      51         """
      52         Runs inference on a batch of multimodal windows.
      53         """
      54         batch_inputs = {k: v.to(self.device) for k, v in batch_inputs.items()}
      55
      56         outputs = self.model(batch_inputs)
      57         probs = torch.softmax(outputs, dim=1)
      58         pred_indices = torch.argmax(probs, dim=1).cpu().numpy()
      59
      60         results = []
      61         for i in range(len(pred_indices)):
      62             results.append({
      63                 "prediction": self.class_names[pred_indices[i]],
      64                 "prediction_id": int(pred_indices[i]),
      65                 "probabilities": probs[i].cpu().numpy().tolist(),
      66                 "confidence": probs[i, pred_indices[i]].item()
      67             })
      68         return results

  ✓  WriteFile  run_data_audit.py → Accepted (+42, -0)

       1 import argparse
       2 import yaml
       3 import os
       4 import sys
       5
       6 # Add root directory to path
       7 sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
       8
       9 from src.evaluation.data_quality_audit import run_data_audit_report
      10
      11 def main():
      12     parser = argparse.ArgumentParser(description="Run Data Quality Audit for Multimodal Emotion Recordings")
      13     parser.add_argument("--config", type=str, default="configs/audit_config.yaml", help="Path to audit config")
      14     parser.add_argument("--base_dir", type=str, help="Override base directory for recordings")
      15     parser.add_argument("--output", type=str, help="Override output report path")
      16
      17     args = parser.parse_args()
      18
      19     if not os.path.exists(args.config):
      20         print(f"Error: Config file {args.config} not found.")
      21         return
      22
      23     with open(args.config, "r") as f:
      24         config = yaml.safe_load(f)
      25
      26     # Overrides
      27     if args.base_dir:
      28         config.setdefault("audit", {})["base_output_dir"] = args.base_dir
      29     if args.output:
      30         config.setdefault("audit", {})["output_report_path"] = args.output
      31
      32     print("Starting Data Quality Audit...")
      33     results = run_data_audit_report(config)
      34
      35     print(f"\nAudit complete. Total sessions processed: {results['total_sessions_found']}")
      36     print(f"Overall Status: {results['overall_status']}")
      37
      38     report_path = config.get("audit", {}).get("output_report_path", "./outputs/data_audit_report.json")
      39     print(f"Full report saved to: {report_path}")
      40
      41 if __name__ == "__main__":
      42     main()

  ✓  ReadFile  src/data/dataset.py
  ✓  ReadFile  src/data/window_builder.py
  ✓  Edit  dataset.py → Accepted (+45, -0)

      100       val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
      101
      102       return train_loader, val_loader
      103 +
      104 + def load_all_sessions(base_dir: str) -> List[Dict[str, Any]]:
      105 +     """
      106 +     Finds and loads all session data from base_dir.
      107 +     Returns a list of dictionaries, one per session.
      108 +     """
      109 +     session_dirs = [d for d in glob.glob(os.path.join(base_dir, "*_*")) if os.path.isdir(d)]
      110 +     all_sessions = []
      111 +
      112 +     for s_dir in session_dirs:
      113 +         session_id = os.path.basename(s_dir)
      114 +         # Extract subject_id from folder name like 'S001_20231010_120000'
      115 +         subject_id = session_id.split("_")[0]
      116 +
      117 +         session_data = {
      118 +             "session_id": session_id,
      119 +             "subject_id": subject_id,
      120 +         }
      121 +
      122 +         # Mapping filenames to keys
      123 +         file_map = {
      124 +             "frame_timestamps": "frame_timestamps.npy",
      125 +             "y_aligned": "y_aligned.npy",
      126 +             "X_video_aligned": "X_video_aligned.npy",
      127 +             "X_eeg_raw": "X_eeg_raw.npy",
      128 +             "eeg_timestamps": "eeg_timestamps.npy",
      129 +             "X_fnirs_aligned": "X_fnirs_aligned.npy",
      130 +             "fnirs_timestamps": "fnirs_timestamps.npy"
      131 +         }
      132 +
      133 +         missing_critical = False
      134 +         for key, fname in file_map.items():
      135 +             fpath = os.path.join(s_dir, fname)
      136 +             if os.path.exists(fpath):
      137 +                 # Use mmap_mode='r' for video to save RAM
      138 +                 mmap = 'r' if "video" in key or "eeg" in key else None
      139 +                 session_data[key] = np.load(fpath, mmap_mode=mmap)
      140 +             elif key in ["frame_timestamps", "y_aligned"]: # Critical files
      141 +                 missing_critical = True
      142 +                 break
      143 +
      144 +         if not missing_critical:
      145 +             all_sessions.append(session_data)
      146 +
      147 +     return all_sessions

  ✓  WriteFile  train.py → Accepted (+91, -0)

       1 import argparse
       2 import yaml
       3 import os
       4 import sys
       5 import torch
       6 import numpy as np
       7
       8 # Add root directory to path
       9 sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
      10
      11 from src.data.dataset import load_all_sessions, get_train_val_loaders
      12 from src.data.window_builder import MultimodalWindowBuilder
      13 from src.models.multimodal_classifier import MultimodalClassifier
      14 from src.training.trainer import MultimodalTrainer
      15 from src.training.utils import set_seed
      16
      17 def main():
      18     parser = argparse.ArgumentParser(description="Train Multimodal Emotion Classifier")
      19     parser.add_argument("--config", type=str, default="configs/base_config.yaml", help="Path to base config")
      20     parser.add_argument("--val_subject", type=str, help="Subject ID to use for validation (LOSO)")
      21
      22     args = parser.parse_args()
      23
      24     if not os.path.exists(args.config):
      25         print(f"Error: Config file {args.config} not found.")
      26         return
      27
      28     with open(args.config, "r") as f:
      29         config = yaml.safe_load(f)
      30
      31     set_seed(config.get("training", {}).get("seed", 42))
      32     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
      33
      34     # 1. Load Data
      35     base_dir = config["data"]["base_output_dir"]
      36     print(f"Loading sessions from {base_dir}...")
      37     sessions = load_all_sessions(base_dir)
      38     if not sessions:
      39         print("No sessions found. Check your data paths.")
      40         return
      41
      42     subjects = sorted(list(set(s["subject_id"] for s in sessions)))
      43     print(f"Found {len(sessions)} sessions across {len(subjects)} subjects: {subjects}")
      44
      45     # 2. Build Windows
      46     print("Building multimodal windows...")
      47     wb = MultimodalWindowBuilder(
      48         window_sec=config["data"]["window_sec"],
      49         stride_sec=config["data"]["stride_sec"],
      50         modality_lags_sec=config["data"].get("modality_lags_sec")
      51     )
      52
      53     all_windows = []
      54     for s in sessions:
      55         all_windows.extend(wb.extract_windows_for_session(s))
      56     print(f"Total windows extracted: {len(all_windows)}")
      57
      58     # 3. LOSO Validation Split
      59     val_subject = args.val_subject or subjects[0]
      60     print(f"Validation subject: {val_subject}")
      61
      62     train_loader, val_loader = get_train_val_loaders(sessions, all_windows, config, val_subject)
      63
      64     # 4. Initialize Model
      65     print("Initializing model...")
      66     model = MultimodalClassifier(config)
      67
      68     # Optional: Calculate class weights for imbalance
      69     labels = [w["label"] for w in all_windows if w["subject_id"] != val_subject]
      70     class_counts = np.bincount(labels, minlength=4)
      71     # Avoid division by zero
      72     class_counts = np.maximum(class_counts, 1)
      73     class_weights = torch.tensor(1.0 / class_counts, dtype=torch.float32)
      74     class_weights = class_weights / class_weights.sum() * 4.0
      75     print(f"Class weights: {class_weights.tolist()}")
      76
      77     # 5. Initialize Trainer
      78     trainer = MultimodalTrainer(
      79         model=model,
      80         config=config,
      81         train_loader=train_loader,
      82         val_loader=val_loader,
      83         device=device,
      84         class_weights=class_weights
      85     )
      86
      87     # 6. Fit
      88     trainer.fit()
      89
      90 if __name__ == "__main__":
      91     main()

  ✓  WriteFile  evaluate.py → Accepted (+100, -0)

        1 import argparse
        2 import yaml
        3 import os
        4 import sys
        5 import torch
        6 import numpy as np
        7 import json
        8 from sklearn.metrics import confusion_matrix
        9 import matplotlib.pyplot as plt
       10 import seaborn as sns
       11
       12 # Add root directory to path
       13 sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
       14
       15 from src.data.dataset import load_all_sessions, get_train_val_loaders
       16 from src.data.window_builder import MultimodalWindowBuilder
       17 from src.inference.predictor import MultimodalPredictor
       18 from src.evaluation.metrics import compute_classification_metrics
       19
       20 def main():
       21     parser = argparse.ArgumentParser(description="Evaluate Multimodal Emotion Classifier")
       22     parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
       23     parser.add_argument("--val_subject", type=str, help="Subject ID to use for evaluation")
       24     parser.add_argument("--output_dir", type=str, default="./outputs/evaluation", help="Output directory for results")
       25
       26     args = parser.parse_args()
       27
       28     os.makedirs(args.output_dir, exist_ok=True)
       29
       30     device = "cuda" if torch.cuda.is_available() else "cpu"
       31     predictor = MultimodalPredictor(args.checkpoint, device=device)
       32     config = predictor.config
       33
       34     # 1. Load Data
       35     base_dir = config["data"]["base_output_dir"]
       36     print(f"Loading sessions from {base_dir}...")
       37     sessions = load_all_sessions(base_dir)
       38     subjects = sorted(list(set(s["subject_id"] for s in sessions)))
       39
       40     val_subject = args.val_subject or subjects[0]
       41     print(f"Evaluating on subject: {val_subject}")
       42
       43     # 2. Build Windows
       44     wb = MultimodalWindowBuilder(
       45         window_sec=config["data"]["window_sec"],
       46         stride_sec=config["data"]["stride_sec"],
       47         modality_lags_sec=config["data"].get("modality_lags_sec")
       48     )
       49
       50     val_windows = []
       51     for s in sessions:
       52         if s["subject_id"] == val_subject:
       53             val_windows.extend(wb.extract_windows_for_session(s))
       54
       55     if not val_windows:
       56         print(f"No windows found for validation subject {val_subject}.")
       57         return
       58
       59     # 3. Prepare DataLoader
       60     from src.data.dataset import MultimodalDataset
       61     from torch.utils.data import DataLoader
       62
       63     val_dataset = MultimodalDataset(sessions, val_windows, config)
       64     val_loader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=2)
       65
       66     # 4. Inference
       67     all_preds = []
       68     all_labels = []
       69
       70     print("Running inference...")
       71     for batch in val_loader:
       72         labels = batch.pop("label")
       73         results = predictor.predict_batch(batch)
       74         all_preds.extend([r["prediction_id"] for r in results])
       75         all_labels.extend(labels.numpy())
       76
       77     # 5. Compute Metrics
       78     metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
       79     print("\nEvaluation Results:")
       80     for k, v in metrics.items():
       81         print(f"{k}: {v:.4f}")
       82
       83     # Save metrics
       84     with open(os.path.join(args.output_dir, f"metrics_{val_subject}.json"), "w") as f:
       85         json.dump(metrics, f, indent=4)
       86
       87     # 6. Confusion Matrix
       88     cm = confusion_matrix(all_labels, all_preds)
       89     plt.figure(figsize=(10, 8))
       90     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
       91                 xticklabels=predictor.class_names,
       92                 yticklabels=predictor.class_names)
       93     plt.xlabel('Predicted')
       94     plt.ylabel('Actual')
       95     plt.title(f'Confusion Matrix - Subject {val_subject}')
       96     plt.savefig(os.path.join(args.output_dir, f"cm_{val_subject}.png"))
       97     print(f"Results saved to {args.output_dir}")
       98
       99 if __name__ == "__main__":
      100     main()

  ✓  ReadFile  src/evaluation/metrics.py
  ✓  Edit  metrics.py → Accepted (+1, -1)

      2   from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, classification_report
      3   from typing import Dict, Any
      4
      5 - def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
      5 + def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
      6       """
      7       Compute Balanced Accuracy, Macro-F1, Confusion Matrix, and detailed classification report.
      8       """

  ✓  ReadFile  configs/base_config.yaml
  ✓  Edit  trainer.py → Accepted (+4, -4)

      28   self.device = device
      29
      30   # Training Hyperparameters
      31 - self.lr = config.get("training", {}).get("learning_rate", 1e-4)
      31 + self.lr = config.get("training", {}).get("lr", 1e-4)
      32   self.weight_decay = config.get("training", {}).get("weight_decay", 1e-5)
      33   self.epochs = config.get("training", {}).get("epochs", 50)
      34 - self.grad_accum_steps = config.get("training", {}).get("grad_accum_steps", 1)
      35 - self.use_amp = config.get("training", {}).get("use_amp", True)
      36 - self.early_stopping_patience = config.get("training", {}).get("patience", 10)
      34 + self.grad_accum_steps = config.get("training", {}).get("gradient_accumulation_steps", 1)
      35 + self.use_amp = config.get("training", {}).get("mixed_precision", True)
      36 + self.early_stopping_patience = config.get("training", {}).get("early_stopping_patience", 10)
      37
      38   # Loss and Optimizer
      39   self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)


✕ [API Error: You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor
  your current usage, head to: https://aistudio.google.com/rate-limit.
  * Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 5, model: gemini-3-flash, description: Generate content requests per minute limit
  exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.
  Please retry in 34.527733519s.
  Suggested retry after 34s.]
  Please wait and try again later. To increase your limits, request a quota increase through AI Studio, or switch to another /auth method


ℹ This request failed. Press F12 for diagnostics, or run /settings and change "Error Verbosity" to full for full details.

 > continue


  ✓  ReadFile  src/models/multimodal_classifier.py
  ✓  WriteFile  __init__.py → Accepted (+1, -5)

      1 - from .multimodal_classifier import MultimodalEmotionClassifier
      2 - from .fusion.cross_modal_attention import CrossModalAttentionFusion
      3 - from .backbones.video_encoder import VideoEncoder
      4 - from .backbones.eeg_encoder import EEGEncoder
      5 - from .backbones.fnirs_encoder import FNIRSEncoder
      1 + from .multimodal_classifier import MultimodalEmotionClassifier as MultimodalClassifier

  ✓  WriteFile  __init__.py → Accepted (+1, -0)

      1 from .predictor import MultimodalPredictor

  ✓  WriteFile  __init__.py → Accepted (+1, -0)

      1 # Deep Multimodal Emotion Classification Source

  ✓  WriteFile  README.md → Accepted (+39, -159)

        1 - # Multimodal Synchronized Recorder (fNIRS + EEG + Basler 150fps)
        1 + # Deep Multimodal Emotion Classification
        2
        3 - A synchronized recording, post-processing, and quality-control visualization system for brain signals (**NIRx fNIRS** and **g.tec Unicorn EEG**) combined with high-speed facial
          video capture (**Basler 150fps** direct-to-disk streaming) and controlled video stimulus presentation.
        3 + A modular PyTorch research framework for classifying emotional states (`Rest`, `Positive`, `Neutral`, `Disgust`) using synchronized multimodal recordings:
        4 + - **Basler Laser Speckle Camera** (Raw Video or processed Blood Flow maps)
        5 + - **Unicorn Hybrid Black EEG**
        6 + - **NIRx fNIRS** (Hemodynamic responses)
        7
        5 - ---
        8 + ## Core Features
        9 + - **Dynamic Modality Selection**: Configure active modalities via `configs/base_config.yaml`.
       10 + - **Cross-Modal Attention Fusion**: Robustly aligns modalities with learnable embeddings and modality dropout.
       11 + - **HRF Lag Support**: Handles fNIRS hemodynamic delay (+4.0s default).
       12 + - **Subject-Independent Validation**: Enforces Leave-One-Subject-Out (LOSO) cross-validation.
       13 + - **Data Quality Audit**: Built-in diagnostics for sync jitter, SNR, and baseline separability.
       14
        7 - ## Prerequisites & Software Installation
        8 -
        9 - ### 1. NIRx Aurora (fNIRS Acquisition Software)
       10 - * **Required Version:** `Aurora_Install_2025.2.6`
       11 - * **Download & Install:**
       12 -   1. The `.exe` installer (`Aurora_Install_2025.2.6.exe`) can be downloaded at the following link: **[Download
          Aurora_Install_2025.2.6.exe](https://drive.google.com/file/d/1zoEsckky_Y4tLXFjO6es9Ej1V_vVKtpC/view?usp=drive_link)**
       13 -   2. Run `Aurora_Install_2025.2.6.exe` as Administrator and follow the setup wizard.
       14 -   3. Enable outbound LSL streaming of type `NIRS` (inbound LSL trigger configuration is **not** required).
       15 -
       16 - ### 2. Basler pylon Camera Software Suite
       17 - * **Required Version:** `Basler_pylon_26.10.1_Online`
       18 - * **Download & Install:**
       19 -   1. The online `.exe` installer (`Basler_pylon_26.10.1_Online.exe`) can be downloaded at the following link: **[Download
          Basler_pylon_26.10.1_Online.exe](https://drive.google.com/file/d/1wVwTSgeEtNGgsSFNTvchf2eAYmjLZkcz/view?usp=drive_link)**
       20 -   2. Run the installer and ensure USB3/GigE camera drivers are installed for `pypylon` communication.
       21 -
       22 - ### 3. g.tec Unicorn Suite (EEG Acquisition & LSL Streaming)
       23 - * **Required Version:** `Unicorn Suite 1.24.00 BETA 2621` *(required only if recording Unicorn EEG)*
       24 - * **Download & Install:**
       25 -   1. The installer (`Unicorn Suite 1.24.00 BETA 2621`) can be downloaded at the following link: **[Download Unicorn Suite 1.24.00 BETA
          2621](https://drive.google.com/drive/folders/19NvklmQSqTz8awjzwJdx6WWqz4HvPoOm?usp=drive_link)**
       26 -   2. Install **Unicorn Recorder** and pair the **Unicorn Hybrid Black** headset via Bluetooth.
       27 -
       28 - ---
       29 -
       30 - ## Conda Environment Setup
       31 -
       32 - 1. Open a terminal (or Anaconda Prompt) in the project directory containing `environment.yml`.
       33 - 2. Create and activate the environment:
       34 -    ```bash
       35 -    conda env create -f environment.yml
       36 -    conda activate multimodal-recorder
       37 -    ```
       38 - 3. Verify that the camera drivers and LSL bindings are working properly:
       39 -    ```bash
       40 -    python -c "from pypylon import pylon; import pylsl; print('Environment OK!')"
       41 -    ```
       42 -
       43 - ---
       44 -
       45 - ## Required Directory Structure & Stimulus Setup
       46 -
       47 - 1. **Extract `Finalvid.zip`:** Inside the `Experiments/` folder, extract `Finalvid.zip` into a subfolder named **`Finalvid/`** (e.g., right-click -> *"Extract to Finalvid\"*),
          because the CSV schedules reference paths as `Finalvid\<clip>.mp4`.
       48 - 2. Ensure your working directory matches the layout and paths defined in `src/config.yaml`:
       49 -
       50 - ```text
       51 - project_dir/
       52 - ├── src/                         # Code folder
       53 - │   ├── multimodal_recorder.py   # Main synchronized recording & stimulus presentation script
       54 - │   ├── convert_to_mp4.py        # Converts face_video.avi -> MP4 preview & RGB X_video_aligned.npy
       55 - │   ├── visualize_session.py     # Generates diagnostic PNG plots (requires convert_to_mp4.py first)
       56 - │   └── config.yaml              # Experiment and hardware configuration
       57 - ├── Experiments/                 # Base folder defined in video_base_dir
       58 - │   ├── Speckle_1.csv            # Stimulus schedule files
       59 - │   ├── ...
       60 - │   ├── Speckle_6.csv
       61 - │   └── Finalvid/                # Extracted video clips referenced inside the CSV schedules
       62 - │       ├── dogtail.mp4
       63 - │       └── ...
       64 - └── environment.yml              # Conda dependencies file
       15 + ## Installation
       16 + ```bash
       17 + conda env create -f environment.yml
       18 + conda activate emotion-classification
       19 + # or
       20 + pip install -r requirements.txt
       21   ```
       22
      ═════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
       67 - ### How Stimulus Presentation & Automatic Emotion Labeling Work
       68 - * When `stimuli.enabled: true` in `config.yaml`, `multimodal_recorder.py` parses `Speckle_1.csv`–`Speckle_6.csv` and verifies that all referenced `.mp4` files exist inside
          `Experiments/Finalvid/`.
       69 - * **Timeline Structure:** Starts with a `30s` initial baseline (`INITIAL_BASELINE`), plays the stimulus clips full-screen (`Subject_Stimulus` window), automatically inserts `12s`
          HRF rest periods (`inter_subblock_rest_sec`) between every 3-video emotion triplet (`Positive` -> `Neutral` -> `Disgust`), and inserts `15s` rest periods (`inter_block_rest_sec`)
          between blocks.
       70 - * **Automatic Emotion Labels:** Each clip is automatically mapped to `0=Rest`, `1=Positive`, `2=Neutral`, or `3=Disgust` and saved frame-by-frame in `y_aligned.npy` and
          `event_markers.csv`.
       23 + ## Repository Structure
       24 + - `configs/`: YAML configurations for training and auditing.
       25 + - `src/data/`: Preprocessing, windowing, and PyTorch dataset.
       26 + - `src/models/`: Backbone encoders and fusion modules.
       27 + - `src/evaluation/`: Metrics and quality audit logic.
       28 + - `src/training/`: Trainer class and utility functions.
       29 + - `src/inference/`: Predictor class for production use.
       30 + - `scripts/`: CLI entrypoints for auditing, training, and evaluation.
       31
      ═════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
       72 - ---
       32 + ## Usage
       33
      ═════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
       74 - ## Step-by-Step Pre-Experiment Preparation
       75 -
       76 - ### Step 1: Prepare & Focus the Basler Camera
       77 - 1. Connect the Basler camera to your computer via USB3/GigE.
       78 - 2. *(Recommended)* Open **Basler Pylon Viewer** briefly to verify lens focus and exposure/aperture on the participant's face.
       79 - 3. **Close Basler Pylon Viewer completely** before running the Python script (only one application can access the camera stream at a time).
       80 -
       81 - ### Step 2: Configure & Start NIRx Aurora (fNIRS)
       82 - 1. Power on the **NIRSport 2** device and launch **NIRx Aurora** (`v2025.2.6`).
       83 - 2. Select your montage/configuration (e.g., `Standard_Prefrontal_8x8`) and connect to the device.
       84 -    * *Note:* Aurora broadcasts LSL automatically under `Data out stream name: Aurora` (`type='NIRS'`). No manual LSL checkbox or green trigger light is needed.
       85 - 3. Place the cap on the participant and click **Optimize** (Signal Optimization) until channels turn **green**.
       86 - 4. Click **Start** (or **Preview** / **Record** if you also want a `.snirf` backup) so live fNIRS signals are actively streaming on the Aurora screen.
       87 -
       88 - ### Step 3: Configure & Start Unicorn Recorder (EEG)
       89 - 1. Power on the **Unicorn** unit and connect it via Bluetooth.
       90 - 2. Open **Unicorn Recorder** (`Unicorn Suite 1.24.00 BETA 2621`):
       91 -    * In the **`Device`** tab, leave all eight `Digital Out 0–7` switches set to **`OFF`** (these are hardware TTL trigger outputs, not EEG channels).
       92 -    * In the **`Network`** tab, enable **`Processed Data LSL Output`** (and ensure the **50 Hz Notch filter** is enabled in signal processing settings to prevent power-line hum).
       93 - 3. Click the **Play** button (top-left triangle) or open the **`Acquisition`** tab and verify that all 8 EEG channels (`Fz, C3, Cz, C4, Pz, PO7, Oz, PO8`) are streaming cleanly.
       94 -
       95 - ### Step 4: Review `src/config.yaml`
       96 - * Verify `video_base_dir` points to `./Experiments` (the script automatically resolves `./Experiments` whether launched from the project root or from inside `src/`).
       97 - * Optionally set `subject_id` in advance, or leave it blank (`""`) to enter it interactively at runtime.
       98 -
       99 - ---
      100 -
      101 - ## Running a Recording Session (Live Preview -> Recording)
      102 -
      103 - 1. From the **project root directory** inside the Conda environment, run:
      104 -    ```bash
      105 -    python src/multimodal_recorder.py --config src/config.yaml
      106 -    ```
      107 - 2. Enter the **Subject ID** when prompted (if not set in `config.yaml`).
      108 - 3. **Live Preview Mode (Zero Data Recorded Yet):**
      109 -    * Before recording begins, two interactive windows open immediately so you can verify the entire setup without polluting your dataset:
      110 -      1. **`Subject_Stimulus`:** Displays the **frozen first frame of the first video clip** full-screen on the participant's monitor to verify framing, lighting, and display
          alignment.
      111 -      2. **`Operator Preview`:** Displays the **live Basler camera feed** (upscaled to `640x480` for focus inspection) with a real-time green/orange HUD confirming active LSL
          signal reception from **fNIRS (Aurora)** and **Unicorn EEG**.
      112 -    * No frames or sensor samples are saved to disk or RAM during this preview stage.
      113 - 4. **Start Experiment & Background Recording:**
      114 -    * Once focus and live fNIRS/EEG indicators are green, press **`ENTER` in the terminal** (or **`SPACE` / `ENTER`** while focused on `Operator Preview`).
      115 -    * The system flushes pre-start buffers, immediately begins synchronized background recording across all modalities (saving clean frames without the HUD overlay), and starts

  ✓  ReadFile  requirements.txt
  ✓  Edit  requirements.txt → Accepted (+2, -0)

      12   tensorboard>=2.15.0
      13   wandb>=0.16.3
      14   matplotlib>=3.8.0
      15 + seaborn>=0.13.0
      16 + tqdm>=4.66.0
      17   joblib>=1.3.0
      18   pylsl>=1.16.2


✕ [API Error: You have exhausted your daily quota on this model.]
  Please wait and try again later. To increase your limits, request a quota increase through AI Studio, or switch to another /auth method


ℹ This request failed. Press F12 for diagnostics, or run /settings and change "Error Verbosity" to full for full details.

 > /model


 > continue

✕ [API Error: You have exhausted your daily quota on this model.]
  Please wait and try again later. To increase your limits, request a quota increase through AI Studio, or switch to another /auth method


ℹ This request failed. Press F12 for diagnostics, or run /settings and change "Error Verbosity" to full for full details.

 > /model


 > Read SPEC.md and compare it against all existing files in configs/, src/, and scripts/. Create any missing files, complete any partial files (such as src/evaluation/data_quality_audit.py),
   and verify there are no syntax or import errors. Do not read files inside recordings/ or Experiments/.

✕ [API Error: You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor
  your current usage, head to: https://aistudio.google.com/rate-limit.
  * Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 16000, model: gemma-4-31b, description: Generate content input tokens per
  minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.
  Please retry in 59.785539717s.
  Suggested retry after 59s.]
  Please wait and try again later. To increase your limits, request a quota increase through AI Studio, or switch to another /auth method


ℹ This request failed. Press F12 for diagnostics, or run /settings and change "Error Verbosity" to full for full details.

 > /model


 > Read SPEC.md and compare it against all existing files in configs/, src/, and scripts/. Create any missing files, complete any partial files (such as src/evaluation/data_quality_audit.py),
   and verify there are no syntax or import errors. Do not read files inside recordings/ or Experiments/.

✕ [API Error: You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/docs/rate-limits. To monitor
  your current usage, head to: https://aistudio.google.com/rate-limit.
  * Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 16000, model: gemma-4-26b, description: Generate content input tokens per
  minute limit exceeded on Free Tier. See https://aistudio.google.com/docs/rate-limits.
  Please retry in 50.480038149s.
  Suggested retry after 50s.]
  Please wait and try again later. To increase your limits, request a quota increase through AI Studio, or switch to another /auth method


ℹ This request failed. Press F12 for diagnostics, or run /settings and change "Error Verbosity" to full for full details.

 > /quit

╭─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│                                                                                                                                                                                                 │
│  Agent powering down. Goodbye!                                                                                                                                                                  │
│                                                                                                                                                                                                 │
│  Interaction Summary                                                                                                                                                                            │
│  Session ID:                 c8bb2f20-9f09-499b-904f-cb1f8fd5cf8d                                                                                                                               │
│  Tool Calls:                 49 ( ✓ 49 x 0 )                                                                                                                                                    │
│  Success Rate:               100.0%                                                                                                                                                             │
│  User Agreement:             100.0% (49 reviewed)                                                                                                                                               │
│  Code Changes:               +1592 -197                                                                                                                                                         │
│                                                                                                                                                                                                 │
│  Performance                                                                                                                                                                                    │
│  Wall Time:                  3h 28m 55s                                                                                                                                                         │
│  Agent Active:               2h 58m 58s                                                                                                                                                         │
│    » API Time:               14m 16s (8.0%)                                                                                                                                                     │
│    » Tool Time:              2h 44m 42s (92.0%)                                                                                                                                                 │
│                                                                                                                                                                                                 │
│                                                                                                                                                                                                 │
│  Model Usage                                                                                                                                                                                    │
│  Use /model to view model quota information                                                                                                                                                     │
│                                                                                                                                                                                                 │
│  Model                           Reqs  Input Tokens   Cache Reads Output Tokens                                                                                                                 │
│  ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────  │
│  gemini-3.5-flash-lite             28       626,966       543,652        10,805                                                                                                                 │
│    ↳ main                          26       626,295       543,652        10,748                                                                                                                 │
│    ↳ utility_router                 1           671             0            57                                                                                                                 │
│    ↳ utility_summarizer             1             0             0             0                                                                                                                 │
│  gemini-3.8-flash                  25       139,135        94,872         4,449                                                                                                                 │
│    ↳ main                          25       139,135        94,872         4,449                                                                                                                 │
│  gemini-3-flash-preview            26       780,205       627,099         9,898                                                                                                                 │
│    ↳ main                          24       724,415       602,689         7,807                                                                                                                 │
│    ↳ utility_compressor             2        55,790        24,410         2,091                                                                                                                 │
│  gemma-4-31b-it                     2             0             0             0                                                                                                                 │
│    ↳ main                           2             0             0             0                                                                                                                 │
│  gemma-4-26b-a4b-it                 1             0             0             0                                                                                                                 │
│    ↳ main                           1             0             0             0                                                                                                                 │
│  To resume this session: gemini --resume c8bb2f20-9f09-499b-904f-cb1f8fd5cf8d                                                                                                                   │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
(big_brother_agentic_ai_env) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$ find configs src scripts -maxdepth 4 -type f | sort
configs/audit_config.yaml
configs/base_config.yaml
scripts/evaluate.py
scripts/run_data_audit.py
scripts/train.py
src/__init__.py
src/data/__init__.py
src/data/dataset.py
src/data/preprocessing.py
src/data/speckle_transforms.py
src/data/window_builder.py
src/evaluation/__init__.py
src/evaluation/data_quality_audit.py
src/evaluation/metrics.py
src/inference/__init__.py
src/inference/predictor.py
src/models/__init__.py
src/models/backbones/__init__.py
src/models/backbones/eeg_encoder.py
src/models/backbones/fnirs_encoder.py
src/models/backbones/video_encoder.py
src/models/fusion/__init__.py
src/models/fusion/cross_modal_attention.py
src/models/multimodal_classifier.py
src/training/__init__.py
src/training/trainer.py
src/training/utils.py
(big_brother_agentic_ai_env) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$ python -c "import src.data, src.models, src.evaluation, src.training, src.inference; print('ALL IMPORTS OK!')"
python -c "import src.data, src.models, src.evaluation, src.training, src.inference; print('ALL IMPORTS OK')"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/data/__init__.py", line 2, in <module>
    from .speckle_transforms import compute_laser_speckle_contrast, apply_video_transforms
  File "/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/data/speckle_transforms.py", line 2, in <module>
    import cv2
ModuleNotFoundError: No module named 'cv2'
(big_brother_agentic_ai_env) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$ pip install opencv-python-headless scipy scikit-learn pyyaml pandas matplotlib seaborn tqdm
Collecting opencv-python-headless
  Downloading opencv_python_headless-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl.metadata (20 kB)
Requirement already satisfied: scipy in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (1.15.3)
Requirement already satisfied: scikit-learn in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (1.7.2)
Requirement already satisfied: pyyaml in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (6.0.3)
Requirement already satisfied: pandas in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (2.3.3)
Requirement already satisfied: matplotlib in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (3.10.9)
Collecting seaborn
  Downloading seaborn-0.13.2-py3-none-any.whl.metadata (5.4 kB)
Requirement already satisfied: tqdm in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (4.67.3)
Requirement already satisfied: numpy>=2 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from opencv-python-headless) (2.2.6)
Requirement already satisfied: joblib>=1.2.0 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from scikit-learn) (1.5.3)
Requirement already satisfied: threadpoolctl>=3.1.0 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from scikit-learn) (3.6.0)
Requirement already satisfied: python-dateutil>=2.8.2 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from pandas) (2.9.0.post0)
Requirement already satisfied: pytz>=2020.1 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from pandas) (2026.1.post1)
Requirement already satisfied: tzdata>=2022.7 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from pandas) (2026.2)
Requirement already satisfied: contourpy>=1.0.1 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from matplotlib) (1.3.2)
Requirement already satisfied: cycler>=0.10 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from matplotlib) (0.12.1)
Requirement already satisfied: fonttools>=4.22.0 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from matplotlib) (4.62.1)
Requirement already satisfied: kiwisolver>=1.3.1 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from matplotlib) (1.5.0)
Requirement already satisfied: packaging>=20.0 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from matplotlib) (26.2)
Requirement already satisfied: pillow>=8 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from matplotlib) (12.1.1)
Requirement already satisfied: pyparsing>=3 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from matplotlib) (3.3.2)
Requirement already satisfied: six>=1.5 in /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env/lib/python3.10/site-packages (from python-dateutil>=2.8.2->pandas) (1.17.0)
Downloading opencv_python_headless-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl (63.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 63.7/63.7 MB 54.0 MB/s  0:00:01
Downloading seaborn-0.13.2-py3-none-any.whl (294 kB)
Installing collected packages: opencv-python-headless, seaborn
Successfully installed opencv-python-headless-5.1.0.95 seaborn-0.13.2

[notice] A new release of pip is available: 26.1 -> 26.3.1
[notice] To update, run: pip install --upgrade pip
(big_brother_agentic_ai_env) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$ python -c "import src.data, src.models, src.evaluation, src.training, src.inference; print('ALL IMPORTS OK')"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/models/__init__.py", line 1, in <module>
    from .multimodal_classifier import MultimodalEmotionClassifier as MultimodalClassifier
  File "/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/models/multimodal_classifier.py", line 5, in <module>
    from .backbones.video_encoder import VideoEncoder
  File "/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/models/backbones/__init__.py", line 1, in <module>
    from .video_encoder import VideoEncoder
  File "/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/models/backbones/video_encoder.py", line 3, in <module>
    import timm
ModuleNotFoundError: No module named 'timm'
(big_brother_agentic_ai_env) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$ conda env list
# conda environments:
#
base                     /home/jomul/anaconda3_wsl
big_brother_agentic_ai_env  *  /home/jomul/anaconda3_wsl/envs/big_brother_agentic_ai_env
foreSightHW_env          /home/jomul/anaconda3_wsl/envs/foreSightHW_env
lite3_env                /home/jomul/anaconda3_wsl/envs/lite3_env
medical-rag              /home/jomul/anaconda3_wsl/envs/medical-rag
specdistill              /home/jomul/anaconda3_wsl/envs/specdistill

(big_brother_agentic_ai_env) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$ conda create -n emotion-classification python=3.10 -y
conda activate emotion-classification
pip install --upgrade pip
pip install -r requirements.txt
Retrieving notices: ...working... done
Channels:
 - defaults
Platform: linux-64
Collecting package metadata (repodata.json): done
Solving environment: done

## Package Plan ##

  environment location: /home/jomul/anaconda3_wsl/envs/emotion-classification

  added / updated specs:
    - python=3.10


The following packages will be downloaded:

    package                    |            build
    ---------------------------|-----------------
    ca-certificates-2026.12.3  |       h59cdc77_0         110 KB
    openssl-3.5.10             |       h1b28b03_0         5.7 MB
    packaging-26.3             |  py310h06a4308_0         329 KB
    python-3.10.22             |       hd9cb797_1        24.4 MB
    setuptools-84.2.1          |  py310h06a4308_0         1.0 MB
    wheel-0.48.0               |  py310h06a4308_0          59 KB
    ------------------------------------------------------------
                                           Total:        31.6 MB

The following NEW packages will be INSTALLED:

  _libgcc_mutex      pkgs/main/linux-64::_libgcc_mutex-0.1-main
  _openmp_mutex      pkgs/main/linux-64::_openmp_mutex-5.1-52_gnu
  bzip2              pkgs/main/linux-64::bzip2-1.0.8-h5eee18b_6
  ca-certificates    pkgs/main/noarch::ca-certificates-2026.12.3-h59cdc77_0
  ld_impl_linux-64   pkgs/main/linux-64::ld_impl_linux-64-2.44-h9e0c5a2_3
  libexpat           pkgs/main/linux-64::libexpat-2.10.0-h7354ed3_0
  libffi             pkgs/main/linux-64::libffi-3.4.8-h06d3fd0_3
  libgcc             pkgs/main/linux-64::libgcc-15.2.0-h69a1729_8
  libgcc-ng          pkgs/main/linux-64::libgcc-ng-15.2.0-h166f726_8
  libnsl             pkgs/main/linux-64::libnsl-2.0.0-h5eee18b_0
  libstdcxx          pkgs/main/linux-64::libstdcxx-15.2.0-h39759b7_8
  libuuid            pkgs/main/linux-64::libuuid-1.41.5-h5eee18b_0
  libxcb             pkgs/main/linux-64::libxcb-1.17.0-h9b100fa_0
  libzlib            pkgs/main/linux-64::libzlib-1.3.2-h47b2149_0
  ncurses            pkgs/main/linux-64::ncurses-6.6-hfaaeb4e_0
  openssl            pkgs/main/linux-64::openssl-3.5.10-h1b28b03_0
  packaging          pkgs/main/linux-64::packaging-26.3-py310h06a4308_0
  pip                pkgs/main/noarch::pip-26.2.2-pyhc872135_0
  pthread-stubs      pkgs/main/linux-64::pthread-stubs-0.3-h47b2149_2
  python             pkgs/main/linux-64::python-3.10.22-hd9cb797_1
  readline           pkgs/main/linux-64::readline-8.3-hc2a1206_0
  setuptools         pkgs/main/linux-64::setuptools-84.2.1-py310h06a4308_0
  sqlite             pkgs/main/linux-64::sqlite-3.54.1-h795bf6d_0
  tk                 pkgs/main/linux-64::tk-8.6.15-h54e0aa7_0
  tzdata             pkgs/main/noarch::tzdata-2026c-he532380_0
  wheel              pkgs/main/linux-64::wheel-0.48.0-py310h06a4308_0
  xorg-libx11        pkgs/main/linux-64::xorg-libx11-1.8.14-h65de747_0
  xorg-libxau        pkgs/main/linux-64::xorg-libxau-1.0.12-h9b100fa_0
  xorg-libxdmcp      pkgs/main/linux-64::xorg-libxdmcp-1.1.5-h9b100fa_0
  xorg-xorgproto     pkgs/main/linux-64::xorg-xorgproto-2025.1-h47b2149_0
  xz                 pkgs/main/linux-64::xz-5.8.4-h140a991_0
  zlib               pkgs/main/linux-64::zlib-1.3.2-h47b2149_0



Downloading and Extracting Packages:

Preparing transaction: done
Verifying transaction: done
Executing transaction: done
#
# To activate this environment, use
#
#     $ conda activate emotion-classification
#
# To deactivate an active environment, use
#
#     $ conda deactivate

Requirement already satisfied: pip in /home/jomul/anaconda3_wsl/envs/emotion-classification/lib/python3.10/site-packages (26.2.2)
Collecting pip
  Downloading pip-26.3.1-py3-none-any.whl.metadata (4.6 kB)
Downloading pip-26.3.1-py3-none-any.whl (2.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.0/2.0 MB 10.3 MB/s  0:00:00
Installing collected packages: pip
  Attempting uninstall: pip
    Found existing installation: pip 26.2.2
    Uninstalling pip-26.2.2:
      Successfully uninstalled pip-26.2.2
Successfully installed pip-26.3.1
Collecting torch>=2.2.0 (from -r requirements.txt (line 1))
  Downloading torch-2.14.1-cp310-cp310-manylinux_2_28_x86_64.whl.metadata (37 kB)
Collecting torchvision>=0.17.0 (from -r requirements.txt (line 2))
  Downloading torchvision-0.29.2-py3-none-manylinux_2_28_x86_64.whl.metadata (5.7 kB)
Collecting transformers>=4.38.0 (from -r requirements.txt (line 3))
  Using cached transformers-5.20.2-py3-none-any.whl.metadata (31 kB)
Collecting timm>=0.9.16 (from -r requirements.txt (line 4))
  Downloading timm-1.0.32-py3-none-any.whl.metadata (44 kB)
Collecting numpy>=1.26.0 (from -r requirements.txt (line 5))
  Downloading numpy-2.2.6-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl.metadata (62 kB)
Collecting scipy>=1.12.0 (from -r requirements.txt (line 6))
  Downloading scipy-1.15.3-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl.metadata (61 kB)
Collecting pandas>=2.2.0 (from -r requirements.txt (line 7))
  Downloading pandas-2.3.3-cp310-cp310-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl.metadata (91 kB)
Collecting pyyaml>=6.0.1 (from -r requirements.txt (line 8))
  Downloading pyyaml-6.0.5-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (2.3 kB)
Collecting scikit-learn>=1.4.0 (from -r requirements.txt (line 9))
  Downloading scikit_learn-1.7.2-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (11 kB)
Collecting mne>=1.7.0 (from -r requirements.txt (line 10))
  Downloading mne-1.12.1-py3-none-any.whl.metadata (16 kB)
Collecting opencv-python>=4.9.0 (from -r requirements.txt (line 11))
  Downloading opencv_python-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl.metadata (20 kB)
Collecting tensorboard>=2.15.0 (from -r requirements.txt (line 12))
  Downloading tensorboard-2.22.0-py3-none-any.whl.metadata (1.8 kB)
Collecting wandb>=0.16.3 (from -r requirements.txt (line 13))
  Downloading wandb-0.32.0-py3-none-manylinux_2_28_x86_64.whl.metadata (12 kB)
Collecting matplotlib>=3.8.0 (from -r requirements.txt (line 14))
  Downloading matplotlib-3.10.9-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (52 kB)
Collecting seaborn>=0.13.0 (from -r requirements.txt (line 15))
  Using cached seaborn-0.13.2-py3-none-any.whl.metadata (5.4 kB)
Collecting tqdm>=4.66.0 (from -r requirements.txt (line 16))
  Downloading tqdm-4.70.2-py3-none-any.whl.metadata (57 kB)
Collecting joblib>=1.3.0 (from -r requirements.txt (line 17))
  Using cached joblib-1.6.0-py3-none-any.whl.metadata (6.5 kB)
Collecting pylsl>=1.16.2 (from -r requirements.txt (line 18))
  Downloading pylsl-1.20.1-py3-none-manylinux_2_35_x86_64.whl.metadata (10 kB)
Collecting filelock (from torch>=2.2.0->-r requirements.txt (line 1))
  Downloading filelock-4.1.0-py3-none-any.whl.metadata (2.0 kB)
Collecting typing-extensions>=4.10.0 (from torch>=2.2.0->-r requirements.txt (line 1))
  Using cached typing_extensions-4.16.0-py3-none-any.whl.metadata (3.3 kB)
Requirement already satisfied: setuptools>=77.0.3 in /home/jomul/anaconda3_wsl/envs/emotion-classification/lib/python3.10/site-packages (from torch>=2.2.0->-r requirements.txt (line 1)) (84.2.1)
Collecting sympy>=1.13.3 (from torch>=2.2.0->-r requirements.txt (line 1))
  Using cached sympy-1.14.0-py3-none-any.whl.metadata (12 kB)
Collecting networkx>=2.5.1 (from torch>=2.2.0->-r requirements.txt (line 1))
  Downloading networkx-3.4.2-py3-none-any.whl.metadata (6.3 kB)
Collecting jinja2 (from torch>=2.2.0->-r requirements.txt (line 1))
  Using cached jinja2-3.1.6-py3-none-any.whl.metadata (2.9 kB)
Collecting fsspec>=0.8.5 (from torch>=2.2.0->-r requirements.txt (line 1))
  Downloading fsspec-2026.9.0-py3-none-any.whl.metadata (10 kB)
Collecting cuda-toolkit==13.0.3 (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading cuda_toolkit-13.0.3.0-py2.py3-none-any.whl.metadata (17 kB)
Collecting cuda-bindings<14,>=13.0.3 (from torch>=2.2.0->-r requirements.txt (line 1))
  Downloading cuda_bindings-13.4.4-cp310-cp310-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl.metadata (2.4 kB)
Collecting nvidia-cudnn-cu13==9.24.0.43 (from torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_cudnn_cu13-9.24.0.43-py3-none-manylinux_2_27_x86_64.whl.metadata (1.9 kB)
Collecting nvidia-cusparselt-cu13==0.8.1 (from torch>=2.2.0->-r requirements.txt (line 1))
  Using cached nvidia_cusparselt_cu13-0.8.1-py3-none-manylinux2014_x86_64.whl.metadata (12 kB)
Collecting nvidia-nccl-cu13==2.30.7 (from torch>=2.2.0->-r requirements.txt (line 1))
  Using cached nvidia_nccl_cu13-2.30.7-py3-none-manylinux_2_18_x86_64.whl.metadata (2.1 kB)
Collecting nvidia-nvshmem-cu13==3.4.5 (from torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_nvshmem_cu13-3.4.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (2.1 kB)
Collecting triton~=3.8.0 (from torch>=2.2.0->-r requirements.txt (line 1))
  Downloading triton-3.8.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (978 bytes)
Collecting nvidia-curand==10.4.0.35.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_curand-10.4.0.35-py3-none-manylinux_2_27_x86_64.whl.metadata (1.7 kB)
Collecting nvidia-cublas==13.1.1.3.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_cublas-13.1.1.3-py3-none-manylinux_2_27_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cusolver==12.0.4.66.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_cusolver-12.0.4.66-py3-none-manylinux_2_27_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cusparse==12.6.3.3.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_cusparse-12.6.3.3-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-nvjitlink<14,>=13.0.88 (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_nvjitlink-13.5.79-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl.metadata (968 bytes)
Collecting nvidia-cufile==1.15.1.6.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_cufile-1.15.1.6-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (1.7 kB)
Collecting nvidia-cufft==12.0.0.61.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_cufft-12.0.0.61-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cuda-cupti==13.0.85.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_cuda_cupti-13.0.85-py3-none-manylinux_2_25_x86_64.whl.metadata (1.7 kB)
Collecting nvidia-cuda-runtime==13.0.96.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_cuda_runtime-13.0.96-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (1.7 kB)
Collecting nvidia-nvtx==13.0.85.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_nvtx-13.0.85-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cuda-nvrtc==13.0.88.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.0.3; platform_system == "Linux"->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading nvidia_cuda_nvrtc-13.0.88-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl.metadata (1.7 kB)
Collecting cuda-pathfinder>=1.4.2 (from cuda-bindings<14,>=13.0.3->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading cuda_pathfinder-1.8.3-py3-none-any.whl.metadata (1.9 kB)
Collecting pillow!=8.3.*,>=5.3.0 (from torchvision>=0.17.0->-r requirements.txt (line 2))
  Downloading pillow-12.3.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (9.1 kB)
Collecting huggingface-hub<3.0,>=1.31.0 (from transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading huggingface_hub-2.8.0-py3-none-any.whl.metadata (16 kB)
Requirement already satisfied: packaging>=20.0 in /home/jomul/anaconda3_wsl/envs/emotion-classification/lib/python3.10/site-packages (from transformers>=4.38.0->-r requirements.txt (line 3)) (26.3)
Collecting regex>=2025.10.22 (from transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading regex-2026.9.29-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (40 kB)
Collecting tokenizers<0.24.0,>=0.23.1 (from transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading tokenizers-0.23.3-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl.metadata (9.8 kB)
Collecting typer (from transformers>=4.38.0->-r requirements.txt (line 3))
  Using cached typer-0.29.1-py3-none-any.whl.metadata (16 kB)
Collecting safetensors>=0.8.0 (from transformers>=4.38.0->-r requirements.txt (line 3))
  Using cached safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl.metadata (4.2 kB)
Collecting click<9.0.0,>=8.4.2 (from huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading click-8.5.1-py3-none-any.whl.metadata (2.6 kB)
Collecting hf-xet<2.0.0,>=1.8.0 (from huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading hf_xet-1.8.2-cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (4.9 kB)
Collecting httpx2<3,>=2.0.0 (from huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading httpx2-2.14.0-py3-none-any.whl.metadata (10 kB)
Collecting tomli>=1.1.0 (from huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading tomli-2.5.0-py3-none-any.whl.metadata (10 kB)
Collecting anyio>=4.10 (from httpx2<3,>=2.0.0->huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Using cached anyio-4.16.0-py3-none-any.whl.metadata (4.7 kB)
Collecting httpcore2==2.14.0 (from httpx2<3,>=2.0.0->huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading httpcore2-2.14.0-py3-none-any.whl.metadata (27 kB)
Collecting idna>=3.18 (from httpx2<3,>=2.0.0->huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading idna-3.22-py3-none-any.whl.metadata (7.2 kB)
Collecting truststore>=0.10 (from httpx2<3,>=2.0.0->huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading truststore-0.10.5-py3-none-any.whl.metadata (4.5 kB)
Collecting h11>=0.16 (from httpcore2==2.14.0->httpx2<3,>=2.0.0->huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Using cached h11-0.16.0-py3-none-any.whl.metadata (8.3 kB)
Collecting python-dateutil>=2.8.2 (from pandas>=2.2.0->-r requirements.txt (line 7))
  Downloading python_dateutil-3.0.0-py2.py3-none-any.whl.metadata (8.2 kB)
Collecting pytz>=2020.1 (from pandas>=2.2.0->-r requirements.txt (line 7))
  Using cached pytz-2026.6-py2.py3-none-any.whl.metadata (22 kB)
Collecting tzdata>=2022.7 (from pandas>=2.2.0->-r requirements.txt (line 7))
  Using cached tzdata-2026.6-py2.py3-none-any.whl.metadata (1.4 kB)
Collecting threadpoolctl>=3.1.0 (from scikit-learn>=1.4.0->-r requirements.txt (line 9))
  Using cached threadpoolctl-3.8.0-py3-none-any.whl.metadata (29 kB)
Collecting decorator>=5.1 (from mne>=1.7.0->-r requirements.txt (line 10))
  Downloading decorator-5.3.2-py3-none-any.whl.metadata (4.1 kB)
Collecting lazy-loader>=0.3 (from mne>=1.7.0->-r requirements.txt (line 10))
  Downloading lazy_loader-0.6-py3-none-any.whl.metadata (6.0 kB)
Collecting pooch>=1.5 (from mne>=1.7.0->-r requirements.txt (line 10))
  Downloading pooch-1.9.0-py3-none-any.whl.metadata (10 kB)
Collecting absl-py>=0.4 (from tensorboard>=2.15.0->-r requirements.txt (line 12))
  Downloading absl_py-2.5.1-py3-none-any.whl.metadata (3.3 kB)
Collecting grpcio<2.0,>=1.74.0 (from tensorboard>=2.15.0->-r requirements.txt (line 12))
  Downloading grpcio-1.86.1-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (3.8 kB)
Collecting markdown>=2.6.8 (from tensorboard>=2.15.0->-r requirements.txt (line 12))
  Downloading markdown-3.10.3-py3-none-any.whl.metadata (5.1 kB)
Collecting protobuf<8.0.0,>=6.31.1 (from tensorboard>=2.15.0->-r requirements.txt (line 12))
  Downloading protobuf-7.37.1-cp310-abi3-manylinux2014_x86_64.whl.metadata (587 bytes)
Collecting tensorboard-data-server<0.8.0,>=0.7.0 (from tensorboard>=2.15.0->-r requirements.txt (line 12))
  Downloading tensorboard_data_server-0.7.2-py3-none-manylinux_2_31_x86_64.whl.metadata (1.1 kB)
Collecting werkzeug>=1.0.1 (from tensorboard>=2.15.0->-r requirements.txt (line 12))
  Downloading werkzeug-3.1.9-py3-none-any.whl.metadata (4.1 kB)
Collecting cwevals==0.0.1b3 (from wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading cwevals-0.0.1b3-py3-none-any.whl.metadata (13 kB)
Collecting opentelemetry-api>=1.43.0 (from wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading opentelemetry_api-1.46.2-py3-none-any.whl.metadata (1.5 kB)
Collecting opentelemetry-exporter-otlp-proto-common>=1.43.0 (from wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading opentelemetry_exporter_otlp_proto_common-1.46.2-py3-none-any.whl.metadata (1.9 kB)
Collecting opentelemetry-sdk>=1.43.0 (from wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading opentelemetry_sdk-1.46.2-py3-none-any.whl.metadata (1.7 kB)
Collecting platformdirs (from wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading platformdirs-4.12.4-py3-none-any.whl.metadata (5.5 kB)
Collecting pydantic<3,>=2.6 (from wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading pydantic-2.14.4-py3-none-any.whl.metadata (143 kB)
Collecting requests<3,>=2.0.0 (from wandb>=0.16.3->-r requirements.txt (line 13))
  Using cached requests-2.34.2-py3-none-any.whl.metadata (4.8 kB)
Collecting xxhash>=3.0.0 (from wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading xxhash-4.1.0-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (18 kB)
Collecting distro<2,>=1.7.0 (from cwevals==0.0.1b3->wandb>=0.16.3->-r requirements.txt (line 13))
  Using cached distro-1.9.0-py3-none-any.whl.metadata (6.8 kB)
Collecting httpx<1,>=0.23.0 (from cwevals==0.0.1b3->wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading httpx-0.29.0-py3-none-any.whl.metadata (7.1 kB)
Collecting sniffio (from cwevals==0.0.1b3->wandb>=0.16.3->-r requirements.txt (line 13))
  Using cached sniffio-1.3.1-py3-none-any.whl.metadata (3.9 kB)
Collecting exceptiongroup>=1.0.2 (from anyio>=4.10->httpx2<3,>=2.0.0->huggingface-hub<3.0,>=1.31.0->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading exceptiongroup-1.3.2-py3-none-any.whl.metadata (7.1 kB)
Collecting certifi (from httpx<1,>=0.23.0->cwevals==0.0.1b3->wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading certifi-2026.11.20-py3-none-any.whl.metadata (2.5 kB)
Collecting httpcore==1.* (from httpx<1,>=0.23.0->cwevals==0.0.1b3->wandb>=0.16.3->-r requirements.txt (line 13))
  Using cached httpcore-1.0.9-py3-none-any.whl.metadata (21 kB)
Collecting annotated-types>=0.6.0 (from pydantic<3,>=2.6->wandb>=0.16.3->-r requirements.txt (line 13))
  Using cached annotated_types-0.8.0-py3-none-any.whl.metadata (15 kB)
Collecting pydantic-core==2.50.5 (from pydantic<3,>=2.6->wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading pydantic_core-2.50.5-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (6.6 kB)
Collecting typing-inspection>=0.4.4 (from pydantic<3,>=2.6->wandb>=0.16.3->-r requirements.txt (line 13))
  Using cached typing_inspection-0.4.5-py3-none-any.whl.metadata (2.6 kB)
Collecting charset_normalizer<4,>=2 (from requests<3,>=2.0.0->wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading charset_normalizer-3.5.3-cp310-cp310-manylinux1_x86_64.manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl.metadata (43 kB)
Collecting urllib3<3,>=1.26 (from requests<3,>=2.0.0->wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading urllib3-2.8.1-py3-none-any.whl.metadata (6.9 kB)
Collecting contourpy>=1.0.1 (from matplotlib>=3.8.0->-r requirements.txt (line 14))
  Downloading contourpy-1.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl.metadata (5.5 kB)
Collecting cycler>=0.10 (from matplotlib>=3.8.0->-r requirements.txt (line 14))
  Using cached cycler-0.12.1-py3-none-any.whl.metadata (3.8 kB)
Collecting fonttools>=4.22.0 (from matplotlib>=3.8.0->-r requirements.txt (line 14))
  Downloading fonttools-4.65.0-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (125 kB)
Collecting kiwisolver>=1.3.1 (from matplotlib>=3.8.0->-r requirements.txt (line 14))
  Downloading kiwisolver-1.5.1-cp310-cp310-manylinux_2_12_x86_64.manylinux2010_x86_64.whl.metadata (5.2 kB)
Collecting pyparsing>=3 (from matplotlib>=3.8.0->-r requirements.txt (line 14))
  Downloading pyparsing-3.3.4-py3-none-any.whl.metadata (5.8 kB)
Collecting cloudpickle>=3.0 (from joblib>=1.3.0->-r requirements.txt (line 17))
  Downloading cloudpickle-3.1.3-py3-none-any.whl.metadata (7.1 kB)
Collecting MarkupSafe>=2.0 (from jinja2->torch>=2.2.0->-r requirements.txt (line 1))
  Downloading markupsafe-3.0.4-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (2.7 kB)
Collecting opentelemetry-proto==1.46.2 (from opentelemetry-exporter-otlp-proto-common>=1.43.0->wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading opentelemetry_proto-1.46.2-py3-none-any.whl.metadata (2.4 kB)
Collecting opentelemetry-semantic-conventions==0.67b2 (from opentelemetry-sdk>=1.43.0->wandb>=0.16.3->-r requirements.txt (line 13))
  Downloading opentelemetry_semantic_conventions-0.67b2-py3-none-any.whl.metadata (2.5 kB)
Collecting six>=1.6 (from python-dateutil>=2.8.2->pandas>=2.2.0->-r requirements.txt (line 7))
  Using cached six-1.17.0-py2.py3-none-any.whl.metadata (1.7 kB)
Collecting mpmath<1.4,>=1.1.0 (from sympy>=1.13.3->torch>=2.2.0->-r requirements.txt (line 1))
  Using cached mpmath-1.3.0-py3-none-any.whl.metadata (8.6 kB)
Collecting shellingham>=1.3.0 (from typer->transformers>=4.38.0->-r requirements.txt (line 3))
  Using cached shellingham-1.5.4-py2.py3-none-any.whl.metadata (3.5 kB)
Collecting rich>=13.8.0 (from typer->transformers>=4.38.0->-r requirements.txt (line 3))
  Using cached rich-15.0.0-py3-none-any.whl.metadata (18 kB)
Collecting annotated-doc>=0.0.2 (from typer->transformers>=4.38.0->-r requirements.txt (line 3))
  Using cached annotated_doc-0.0.6-py3-none-any.whl.metadata (6.5 kB)
Collecting markdown-it-py>=2.2.0 (from rich>=13.8.0->typer->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading markdown_it_py-4.4.0-py3-none-any.whl.metadata (8.1 kB)
Collecting pygments<3.0.0,>=2.13.0 (from rich>=13.8.0->typer->transformers>=4.38.0->-r requirements.txt (line 3))
  Downloading pygments-2.21.1-py3-none-any.whl.metadata (2.5 kB)
Collecting mdurl~=0.1 (from markdown-it-py>=2.2.0->rich>=13.8.0->typer->transformers>=4.38.0->-r requirements.txt (line 3))
  Using cached mdurl-0.1.2-py3-none-any.whl.metadata (1.6 kB)
Downloading torch-2.14.1-cp310-cp310-manylinux_2_28_x86_64.whl (554.6 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 554.6/554.6 MB 64.1 MB/s  0:00:08
Downloading cuda_toolkit-13.0.3.0-py2.py3-none-any.whl (2.5 kB)
Downloading nvidia_cudnn_cu13-9.24.0.43-py3-none-manylinux_2_27_x86_64.whl (553.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 553.1/553.1 MB 65.4 MB/s  0:00:07
Using cached nvidia_cusparselt_cu13-0.8.1-py3-none-manylinux2014_x86_64.whl (170.1 MB)
Using cached nvidia_nccl_cu13-2.30.7-py3-none-manylinux_2_18_x86_64.whl (216.0 MB)
Downloading nvidia_nvshmem_cu13-3.4.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (60.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 60.4/60.4 MB 71.6 MB/s  0:00:00
Downloading cuda_bindings-13.4.4-cp310-cp310-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (7.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.2/7.2 MB 71.0 MB/s  0:00:00
Downloading nvidia_cublas-13.1.1.3-py3-none-manylinux_2_27_x86_64.whl (423.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 423.1/423.1 MB 69.0 MB/s  0:00:05
Downloading nvidia_cuda_cupti-13.0.85-py3-none-manylinux_2_25_x86_64.whl (10.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 10.7/10.7 MB 71.4 MB/s  0:00:00
Downloading nvidia_cuda_nvrtc-13.0.88-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (90.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 90.2/90.2 MB 72.4 MB/s  0:00:01
Downloading nvidia_cuda_runtime-13.0.96-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (2.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.2/2.2 MB 64.7 MB/s  0:00:00
Downloading nvidia_cufft-12.0.0.61-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (214.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 214.1/214.1 MB 70.0 MB/s  0:00:03
Downloading nvidia_cufile-1.15.1.6-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (1.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.2/1.2 MB 69.0 MB/s  0:00:00
Downloading nvidia_curand-10.4.0.35-py3-none-manylinux_2_27_x86_64.whl (59.5 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 59.5/59.5 MB 68.8 MB/s  0:00:00
Downloading nvidia_cusolver-12.0.4.66-py3-none-manylinux_2_27_x86_64.whl (200.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 200.9/200.9 MB 68.0 MB/s  0:00:02
Downloading nvidia_cusparse-12.6.3.3-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (145.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 145.9/145.9 MB 70.2 MB/s  0:00:02
Downloading nvidia_nvjitlink-13.5.79-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (47.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 47.3/47.3 MB 72.8 MB/s  0:00:00
Downloading nvidia_nvtx-13.0.85-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl (148 kB)
Downloading triton-3.8.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (247.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 247.8/247.8 MB 69.8 MB/s  0:00:03
Downloading torchvision-0.29.2-py3-none-manylinux_2_28_x86_64.whl (7.6 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.6/7.6 MB 65.3 MB/s  0:00:00
Downloading transformers-5.20.2-py3-none-any.whl (12.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 12.8/12.8 MB 70.0 MB/s  0:00:00
Downloading huggingface_hub-2.8.0-py3-none-any.whl (874 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 874.9/874.9 kB 46.9 MB/s  0:00:00
Downloading click-8.5.1-py3-none-any.whl (126 kB)
Downloading hf_xet-1.8.2-cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (4.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4.4/4.4 MB 77.4 MB/s  0:00:00
Downloading httpx2-2.14.0-py3-none-any.whl (96 kB)
Downloading httpcore2-2.14.0-py3-none-any.whl (84 kB)
Downloading tokenizers-0.23.3-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl (3.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 3.4/3.4 MB 69.8 MB/s  0:00:00
Downloading timm-1.0.32-py3-none-any.whl (2.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.8/2.8 MB 68.2 MB/s  0:00:00
Downloading numpy-2.2.6-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl (16.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 16.8/16.8 MB 70.9 MB/s  0:00:00
Downloading scipy-1.15.3-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl (37.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 37.7/37.7 MB 66.9 MB/s  0:00:00
Downloading pandas-2.3.3-cp310-cp310-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (12.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 12.8/12.8 MB 52.3 MB/s  0:00:00
Downloading pyyaml-6.0.5-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (799 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 799.5/799.5 kB 47.1 MB/s  0:00:00
Downloading scikit_learn-1.7.2-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (9.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 9.7/9.7 MB 72.2 MB/s  0:00:00
Downloading mne-1.12.1-py3-none-any.whl (7.5 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.5/7.5 MB 67.5 MB/s  0:00:00
Downloading opencv_python-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl (79.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 79.2/79.2 MB 68.9 MB/s  0:00:01
Downloading tensorboard-2.22.0-py3-none-any.whl (5.6 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 5.6/5.6 MB 67.7 MB/s  0:00:00
Downloading grpcio-1.86.1-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (7.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.4/7.4 MB 70.2 MB/s  0:00:00
Downloading protobuf-7.37.1-cp310-abi3-manylinux2014_x86_64.whl (360 kB)
Downloading tensorboard_data_server-0.7.2-py3-none-manylinux_2_31_x86_64.whl (6.6 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 6.6/6.6 MB 67.7 MB/s  0:00:00
Using cached typing_extensions-4.16.0-py3-none-any.whl (45 kB)
Downloading wandb-0.32.0-py3-none-manylinux_2_28_x86_64.whl (21.5 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 21.5/21.5 MB 66.9 MB/s  0:00:00
Downloading cwevals-0.0.1b3-py3-none-any.whl (261 kB)
Using cached anyio-4.16.0-py3-none-any.whl (134 kB)
Using cached distro-1.9.0-py3-none-any.whl (20 kB)
Downloading httpx-0.29.0-py3-none-any.whl (73 kB)
Using cached httpcore-1.0.9-py3-none-any.whl (78 kB)
Downloading pydantic-2.14.4-py3-none-any.whl (494 kB)
Downloading pydantic_core-2.50.5-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (2.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.3/2.3 MB 66.0 MB/s  0:00:00
Using cached requests-2.34.2-py3-none-any.whl (73 kB)
Downloading charset_normalizer-3.5.3-cp310-cp310-manylinux1_x86_64.manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl (263 kB)
Downloading idna-3.22-py3-none-any.whl (70 kB)
Downloading urllib3-2.8.1-py3-none-any.whl (137 kB)
Downloading matplotlib-3.10.9-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (8.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8.8/8.8 MB 69.0 MB/s  0:00:00
Using cached seaborn-0.13.2-py3-none-any.whl (294 kB)
Downloading tqdm-4.70.2-py3-none-any.whl (80 kB)
Using cached joblib-1.6.0-py3-none-any.whl (306 kB)
Downloading pylsl-1.20.1-py3-none-manylinux_2_35_x86_64.whl (1.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.4/1.4 MB 10.6 MB/s  0:00:00
Downloading absl_py-2.5.1-py3-none-any.whl (137 kB)
Using cached annotated_types-0.8.0-py3-none-any.whl (13 kB)
Downloading certifi-2026.11.20-py3-none-any.whl (127 kB)
Downloading cloudpickle-3.1.3-py3-none-any.whl (22 kB)
Downloading contourpy-1.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl (325 kB)
Downloading cuda_pathfinder-1.8.3-py3-none-any.whl (62 kB)
Using cached cycler-0.12.1-py3-none-any.whl (8.3 kB)
Downloading decorator-5.3.2-py3-none-any.whl (11 kB)
Downloading exceptiongroup-1.3.2-py3-none-any.whl (16 kB)
Downloading filelock-4.1.0-py3-none-any.whl (133 kB)
Downloading fonttools-4.65.0-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (5.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 5.3/5.3 MB 64.1 MB/s  0:00:00
Downloading fsspec-2026.9.0-py3-none-any.whl (221 kB)
Using cached h11-0.16.0-py3-none-any.whl (37 kB)
Using cached jinja2-3.1.6-py3-none-any.whl (134 kB)
Downloading kiwisolver-1.5.1-cp310-cp310-manylinux_2_12_x86_64.manylinux2010_x86_64.whl (1.6 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.6/1.6 MB 44.1 MB/s  0:00:00
Downloading lazy_loader-0.6-py3-none-any.whl (8.8 kB)
Downloading markdown-3.10.3-py3-none-any.whl (110 kB)
Downloading markupsafe-3.0.4-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (20 kB)
Downloading networkx-3.4.2-py3-none-any.whl (1.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.7/1.7 MB 28.5 MB/s  0:00:00
Downloading opentelemetry_api-1.46.2-py3-none-any.whl (66 kB)
Downloading opentelemetry_exporter_otlp_proto_common-1.46.2-py3-none-any.whl (15 kB)
Downloading opentelemetry_proto-1.46.2-py3-none-any.whl (72 kB)
Downloading opentelemetry_sdk-1.46.2-py3-none-any.whl (143 kB)
Downloading opentelemetry_semantic_conventions-0.67b2-py3-none-any.whl (223 kB)
Downloading pillow-12.3.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (6.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 6.9/6.9 MB 63.3 MB/s  0:00:00
Downloading pooch-1.9.0-py3-none-any.whl (67 kB)
Downloading platformdirs-4.12.4-py3-none-any.whl (32 kB)
Downloading pyparsing-3.3.4-py3-none-any.whl (124 kB)
Downloading python_dateutil-3.0.0-py2.py3-none-any.whl (94 kB)
Using cached pytz-2026.6-py2.py3-none-any.whl (506 kB)
Downloading regex-2026.9.29-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (797 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 797.6/797.6 kB 29.0 MB/s  0:00:00
Using cached safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl (516 kB)
Using cached six-1.17.0-py2.py3-none-any.whl (11 kB)
Using cached sympy-1.14.0-py3-none-any.whl (6.3 MB)
Using cached mpmath-1.3.0-py3-none-any.whl (536 kB)
Using cached threadpoolctl-3.8.0-py3-none-any.whl (32 kB)
Downloading tomli-2.5.0-py3-none-any.whl (14 kB)
Downloading truststore-0.10.5-py3-none-any.whl (19 kB)
Using cached typing_inspection-0.4.5-py3-none-any.whl (14 kB)
Using cached tzdata-2026.6-py2.py3-none-any.whl (348 kB)
Downloading werkzeug-3.1.9-py3-none-any.whl (228 kB)
Downloading xxhash-4.1.0-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (459 kB)
Using cached sniffio-1.3.1-py3-none-any.whl (10 kB)
Using cached typer-0.29.1-py3-none-any.whl (121 kB)
Using cached annotated_doc-0.0.6-py3-none-any.whl (5.3 kB)
Using cached rich-15.0.0-py3-none-any.whl (310 kB)
Downloading pygments-2.21.1-py3-none-any.whl (1.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.3/1.3 MB 50.8 MB/s  0:00:00
Downloading markdown_it_py-4.4.0-py3-none-any.whl (100 kB)
Using cached mdurl-0.1.2-py3-none-any.whl (10.0 kB)
Using cached shellingham-1.5.4-py2.py3-none-any.whl (9.8 kB)
Installing collected packages: pytz, nvidia-nvjitlink, nvidia-cusparselt-cu13, mpmath, cuda-toolkit, xxhash, urllib3, tzdata, typing-extensions, truststore, triton, tqdm, tomli, threadpoolctl, tensorboard-data-server, sympy, sniffio, six, shellingham, safetensors, regex, pyyaml, pyparsing, pygments, protobuf, platformdirs, pillow, nvidia-nvtx, nvidia-nvshmem-cu13, nvidia-nccl-cu13, nvidia-cusparse, nvidia-curand, nvidia-cufile, nvidia-cufft, nvidia-cuda-runtime, nvidia-cuda-nvrtc, nvidia-cuda-cupti, numpy, networkx, mdurl, MarkupSafe, markdown, lazy-loader, kiwisolver, idna, hf-xet, h11, fsspec, fonttools, filelock, distro, decorator, cycler, cuda-pathfinder, cloudpickle, click, charset_normalizer, certifi, annotated-types, annotated-doc, absl-py, werkzeug, typing-inspection, scipy, requests, python-dateutil, pylsl, pydantic-core, opentelemetry-proto, opentelemetry-api, opencv-python, nvidia-cublas, markdown-it-py, joblib, jinja2, httpcore2, httpcore, grpcio, exceptiongroup, cuda-bindings, contourpy, tensorboard, scikit-learn, rich, pydantic, pooch, pandas, opentelemetry-semantic-conventions, opentelemetry-exporter-otlp-proto-common, nvidia-cusolver, nvidia-cudnn-cu13, matplotlib, anyio, typer, seaborn, opentelemetry-sdk, mne, httpx2, httpx, torch, huggingface-hub, cwevals, wandb, torchvision, tokenizers, transformers, timm
Successfully installed MarkupSafe-3.0.4 absl-py-2.5.1 annotated-doc-0.0.6 annotated-types-0.8.0 anyio-4.16.0 certifi-2026.11.20 charset_normalizer-3.5.3 click-8.5.1 cloudpickle-3.1.3 contourpy-1.3.2 cuda-bindings-13.4.4 cuda-pathfinder-1.8.3 cuda-toolkit-13.0.3.0 cwevals-0.0.1b3 cycler-0.12.1 decorator-5.3.2 distro-1.9.0 exceptiongroup-1.3.2 filelock-4.1.0 fonttools-4.65.0 fsspec-2026.9.0 grpcio-1.86.1 h11-0.16.0 hf-xet-1.8.2 httpcore-1.0.9 httpcore2-2.14.0 httpx-0.29.0 httpx2-2.14.0 huggingface-hub-2.8.0 idna-3.22 jinja2-3.1.6 joblib-1.6.0 kiwisolver-1.5.1 lazy-loader-0.6 markdown-3.10.3 markdown-it-py-4.4.0 matplotlib-3.10.9 mdurl-0.1.2 mne-1.12.1 mpmath-1.3.0 networkx-3.4.2 numpy-2.2.6 nvidia-cublas-13.1.1.3 nvidia-cuda-cupti-13.0.85 nvidia-cuda-nvrtc-13.0.88 nvidia-cuda-runtime-13.0.96 nvidia-cudnn-cu13-9.24.0.43 nvidia-cufft-12.0.0.61 nvidia-cufile-1.15.1.6 nvidia-curand-10.4.0.35 nvidia-cusolver-12.0.4.66 nvidia-cusparse-12.6.3.3 nvidia-cusparselt-cu13-0.8.1 nvidia-nccl-cu13-2.30.7 nvidia-nvjitlink-13.5.79 nvidia-nvshmem-cu13-3.4.5 nvidia-nvtx-13.0.85 opencv-python-5.1.0.95 opentelemetry-api-1.46.2 opentelemetry-exporter-otlp-proto-common-1.46.2 opentelemetry-proto-1.46.2 opentelemetry-sdk-1.46.2 opentelemetry-semantic-conventions-0.67b2 pandas-2.3.3 pillow-12.3.0 platformdirs-4.12.4 pooch-1.9.0 protobuf-7.37.1 pydantic-2.14.4 pydantic-core-2.50.5 pygments-2.21.1 pylsl-1.20.1 pyparsing-3.3.4 python-dateutil-3.0.0 pytz-2026.6 pyyaml-6.0.5 regex-2026.9.29 requests-2.34.2 rich-15.0.0 safetensors-0.8.0 scikit-learn-1.7.2 scipy-1.15.3 seaborn-0.13.2 shellingham-1.5.4 six-1.17.0 sniffio-1.3.1 sympy-1.14.0 tensorboard-2.22.0 tensorboard-data-server-0.7.2 threadpoolctl-3.8.0 timm-1.0.32 tokenizers-0.23.3 tomli-2.5.0 torch-2.14.1 torchvision-0.29.2 tqdm-4.70.2 transformers-5.20.2 triton-3.8.0 truststore-0.10.5 typer-0.29.1 typing-extensions-4.16.0 typing-inspection-0.4.5 tzdata-2026.6 urllib3-2.8.1 wandb-0.32.0 werkzeug-3.1.9 xxhash-4.1.0
(emotion-classification) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$ python -c "import torch, src.data, src.models, src.evaluation, src.training, src.inference; print('ALL IMPORTS OK! CUDA available:', torch.cuda.is_available())"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/evaluation/__init__.py", line 1, in <module>
    from .metrics import compute_metrics, print_evaluation_report
ImportError: cannot import name 'compute_metrics' from 'src.evaluation.metrics' (/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/evaluation/metrics.py)
(emotion-classification) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$ cat << 'EOF' > src/evaluation/__init__.py
from .metrics import compute_classification_metrics, compute_classification_metrics as compute_metrics, print_evaluation_report
from .data_quality_audit import run_data_audit_report
EOF

python -c "import torch, src.data, src.models, src.evaluation, src.training, src.inference; print('ALL IMPORTS OK! CUDA available:', torch.cuda.is_available())"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/inference/__init__.py", line 1, in <module>
    from .predictor import MultimodalPredictor
  File "/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/inference/predictor.py", line 6, in <module>
    from src.models.multimodal_classifier import MultimodalClassifier
ImportError: cannot import name 'MultimodalClassifier' from 'src.models.multimodal_classifier' (/mnt/c/Users/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification/src/models/multimodal_classifier.py)
(emotion-classification) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$ echo -e "\nMultimodalClassifier = MultimodalEmotionClassifier" >> src/models/multimodal_classifier.py
python -c "import torch, src.data, src.models, src.evaluation, src.training, src.inference; print('ALL IMPORTS OK! CUDA available:', torch.cuda.is_available())"
ALL IMPORTS OK! CUDA available: True
(emotion-classification) jomul@Jonny-Laptop:/mnt/c/Documents and Settings/jomul/Bar_Ilan_Work/Thesis/deep-multimodal-emotion-classification$