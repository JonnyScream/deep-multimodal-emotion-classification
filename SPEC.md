# Project Specification: deep-multimodal-emotion-classification

## 1. Project Overview & Research Goal
Build a modular, production-grade PyTorch research framework for **Multimodal Emotion Classification** (`Rest`, `Positive`, `Neutral`, `Disgust`).
The system classifies emotional states elicited by short ~4-second video clips using synchronized multimodal recordings:
1. **Basler Laser Speckle Camera (`150 Hz`, `224x224`)**: Captures subcutaneous microvascular blood flow dynamics (supports both **Raw Video** and **Processed Speckle Contrast / Blood Flow maps**).
2. **Unicorn Hybrid Black EEG (`250 Hz`, 7 active channels)**: Captures fast cortical electrical activity.
3. **NIRx fNIRS (`~10.17 Hz`)**: Captures slow hemodynamic responses (HbO/HbR).

### Core Design Principles
- **Config-Driven Modality Selection**: A single YAML config (`configs/experiment_config.yaml`) must dynamically control which modalities are active during training and inference (e.g., `[video]`, `[eeg, fnirs]`, `[video, eeg, fnirs]`), as well as whether the video stream uses raw frames or processed speckle representations.
- **Pretrained Foundation Backbones**: Do not train massive transformers from scratch on small datasets. Use pretrained/foundation backbones per modality (e.g., `VideoMAE` / `ResNet3D` / `EfficientNet+TemporalTransformer` for video/speckle, `PatchTST` / `1D-CNN-Transformer` or pretrained EEG backbones for EEG/fNIRS) fused via a **Cross-Modal Attention Fusion** module with **Modality Dropout** for robustness.
- **Temporal Alignment & HRF Lag Handling**: Must explicitly support configurable temporal offsets (`modality_lag_sec`, e.g., shifting fNIRS by +4.0s to account for Hemodynamic Response Function delay) and multi-window context sequences so Cross-Attention can align fast neural/vascular changes with slow hemodynamic responses.
- **Strict Subject-Independent Validation**: Prevent data leakage across subjects by enforcing Leave-One-Subject-Out (LOSO) or GroupKFold splits by `subject_id`.

---

## 2. Existing Data Format (Input from Acquisition Pipeline)
Each recorded session resides in `<base_output_dir>/<subject_id>_<YYYYMMDD_HHMMSS>/` and contains:
- `face_video.avi` (FFV1 lossless @ 150fps, 224x224) and/or `X_video_aligned.npy` (`[N_frames, 224, 224, 3]`, uint8 RGB).
- `X_fnirs_aligned.npy` (`[N_frames, N_fnirs_ch]`, float32, aligned to camera frames).
- `y_aligned.npy` (`[N_frames]`, int64: `0=Rest, 1=Positive, 2=Neutral, 3=Disgust`).
- `frame_timestamps.npy` (`[N_frames]`, float64 LSL timestamps).
- `fnirs_timestamps.npy` (`[N_frames]`, float64 LSL timestamps).
- `X_eeg_raw.npy` (`[N_eeg_samples, 8]`, float32 @ 250Hz; note: channel index 6 is `"DISCONNECTED"` and must be filtered using `active_channel_indices: [0, 1, 2, 3, 4, 5, 7]`).
- `eeg_timestamps.npy` (`[N_eeg_samples]`, float64 LSL timestamps).
- `event_markers.csv` (`lsl_timestamp,marker,emotion_name,emotion_id`).
- `session_config.yml`.

---

## 3. Required Modular Repository Architecture
Create a clean, decoupled directory layout (no monolithic scripts):

```text
deep-multimodal-emotion-classification/
├── configs/
│   ├── base_config.yaml              # Paths, active modalities, video mode (raw vs processed), HRF lag, model & training hyperparams
│   └── audit_config.yaml             # Settings for data quality & feasibility diagnostics
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocessing.py          # Bandpass filtering (EEG 1-45Hz, fNIRS 0.01-0.2Hz), z-score per session, bad channel removal
│   │   ├── speckle_transforms.py     # Modular interface for raw video vs. Laser Speckle Contrast (spatial/temporal K = std/mean) & blood flow index
│   │   ├── window_builder.py         # LSL-timestamp-based multimodal windowing with configurable per-modality time lags & context history
│   │   └── dataset.py                # PyTorch Dataset (using memory-mapped video loading to avoid RAM overflow) & LOSO/GroupKFold splitters
│   ├── models/
│   │   ├── __init__.py
│   │   ├── backbones/
│   │   │   ├── video_encoder.py      # Pretrained visual/spatiotemporal backbone (e.g., HuggingFace VideoMAE / timm + Temporal Attention)
│   │   │   ├── eeg_encoder.py        # Multi-scale 1D-CNN + Transformer / Pretrained EEG encoder wrapper
│   │   │   └── fnirs_encoder.py      # Temporal Transformer / 1D-ResNet encoder for hemodynamic sequences
│   │   ├── fusion/
│   │   │   └── cross_modal_attention.py # Cross-Modal Attention with learnable modality embeddings & Modality Dropout
│   │   └── multimodal_classifier.py  # Top-level nn.Module dynamically instantiating only enabled modalities from config
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── data_quality_audit.py     # Pre-training audit script: sync jitter check, HRF block-averaging check, SNR, & Linear-Probe baseline separability
│   │   └── metrics.py                # Balanced Accuracy, Macro-F1, Confusion Matrix, per-modality ablation metrics
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                # Training loop with mixed precision (AMP), gradient accumulation, class-weighted loss, early stopping
│   │   └── utils.py                  # Seed fixing, checkpointing, TensorBoard/WandB logging
│   └── inference/
│       ├── __init__.py
│       └── predictor.py              # Standalone inference pipeline loading saved checkpoint + config
├── scripts/
│   ├── run_data_audit.py             # CLI entrypoint to evaluate quality & class separability of existing recordings
│   ├── train.py                      # CLI entrypoint for training & cross-validation
│   └── evaluate.py                   # CLI entrypoint for ablation & inference evaluation
├── requirements.txt
└── README.md
