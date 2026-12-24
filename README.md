# Deep Multimodal Emotion Classification

A modular PyTorch research framework for classifying emotional states (`Rest`, `Positive`, `Neutral`, `Disgust`) using synchronized multimodal recordings:
- **Basler Laser Speckle Camera** (Raw Video or processed Blood Flow maps)
- **Unicorn Hybrid Black EEG**
- **NIRx fNIRS** (Hemodynamic responses)

## Core Features
- **Dynamic Modality Selection**: Configure active modalities via `configs/base_config.yaml`.
- **Cross-Modal Attention Fusion**: Robustly aligns modalities with learnable embeddings and modality dropout.
- **HRF Lag Support**: Handles fNIRS hemodynamic delay (+4.0s default).
- **Subject-Independent Validation**: Enforces Leave-One-Subject-Out (LOSO) cross-validation.
- **Data Quality Audit**: Built-in diagnostics for sync jitter, SNR, and baseline separability.

## Installation
```bash
conda env create -f environment.yml
conda activate emotion-classification
# or
pip install -r requirements.txt
```

## Repository Structure
- `configs/`: YAML configurations for training and auditing.
- `src/data/`: Preprocessing, windowing, and PyTorch dataset.
- `src/models/`: Backbone encoders and fusion modules.
- `src/evaluation/`: Metrics and quality audit logic.
- `src/training/`: Trainer class and utility functions.
- `src/inference/`: Predictor class for production use.
- `scripts/`: CLI entrypoints for auditing, training, and evaluation.

## Usage

### 1. Data Quality Audit
Before training, run the audit to check session health and SNR:
```bash
python scripts/run_data_audit.py --config configs/audit_config.yaml
```

### 2. Training
Train a model using Leave-One-Subject-Out (LOSO) validation:
```bash
python scripts/train.py --config configs/base_config.yaml --val_subject S001
```

### 3. Evaluation
Evaluate a trained model on a specific subject:
```bash
python scripts/evaluate.py --checkpoint outputs/best_model.pt --val_subject S001
```

## License
MIT
