import argparse
import yaml
import os
import sys
import torch
import numpy as np

# Add root directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset import load_all_sessions, get_train_val_loaders
from src.data.window_builder import MultimodalWindowBuilder
from src.models.multimodal_classifier import MultimodalClassifier
from src.training.trainer import MultimodalTrainer
from src.training.utils import set_seed

def main():
    parser = argparse.ArgumentParser(description="Train Multimodal Emotion Classifier")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml", help="Path to base config")
    parser.add_argument("--val_subject", type=str, help="Subject ID to use for validation (LOSO)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print(f"Error: Config file {args.config} not found.")
        return

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    set_seed(config.get("training", {}).get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Data
    base_dir = config["data"]["base_output_dir"]
    print(f"Loading sessions from {base_dir}...")
    sessions = load_all_sessions(base_dir)
    if not sessions:
        print("No sessions found. Check your data paths.")
        return
    
    subjects = sorted(list(set(s["subject_id"] for s in sessions)))
    print(f"Found {len(sessions)} sessions across {len(subjects)} subjects: {subjects}")

    # 2. Build Windows
    print("Building multimodal windows...")
    wb = MultimodalWindowBuilder(
        window_sec=config["data"]["window_sec"],
        stride_sec=config["data"]["stride_sec"],
        modality_lags_sec=config["data"].get("modality_lags_sec")
    )
    
    all_windows = []
    for s in sessions:
        all_windows.extend(wb.extract_windows_for_session(s))
    print(f"Total windows extracted: {len(all_windows)}")

    # 3. LOSO Validation Split
    val_subject = args.val_subject or subjects[0]
    print(f"Validation subject: {val_subject}")
    
    train_loader, val_loader = get_train_val_loaders(sessions, all_windows, config, val_subject)

    # 4. Initialize Model
    print("Initializing model...")
    model = MultimodalClassifier(config)
    
    # Optional: Calculate class weights for imbalance
    labels = [w["label"] for w in all_windows if w["subject_id"] != val_subject]
    class_counts = np.bincount(labels, minlength=4)
    # Avoid division by zero
    class_counts = np.maximum(class_counts, 1)
    class_weights = torch.tensor(1.0 / class_counts, dtype=torch.float32)
    class_weights = class_weights / class_weights.sum() * 4.0
    print(f"Class weights: {class_weights.tolist()}")

    # 5. Initialize Trainer
    trainer = MultimodalTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        class_weights=class_weights
    )

    # 6. Fit
    trainer.fit()

if __name__ == "__main__":
    main()
