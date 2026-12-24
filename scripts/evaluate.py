import argparse
import yaml
import os
import sys
import torch
import numpy as np
import json
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Add root directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset import load_all_sessions, get_train_val_loaders
from src.data.window_builder import MultimodalWindowBuilder
from src.inference.predictor import MultimodalPredictor
from src.evaluation.metrics import compute_classification_metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate Multimodal Emotion Classifier")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--val_subject", type=str, help="Subject ID to use for evaluation")
    parser.add_argument("--output_dir", type=str, default="./outputs/evaluation", help="Output directory for results")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = MultimodalPredictor(args.checkpoint, device=device)
    config = predictor.config
    
    # 1. Load Data
    base_dir = config["data"]["base_output_dir"]
    print(f"Loading sessions from {base_dir}...")
    sessions = load_all_sessions(base_dir)
    subjects = sorted(list(set(s["subject_id"] for s in sessions)))
    
    val_subject = args.val_subject or subjects[0]
    print(f"Evaluating on subject: {val_subject}")

    # 2. Build Windows
    wb = MultimodalWindowBuilder(
        window_sec=config["data"]["window_sec"],
        stride_sec=config["data"]["stride_sec"],
        modality_lags_sec=config["data"].get("modality_lags_sec")
    )
    
    val_windows = []
    for s in sessions:
        if s["subject_id"] == val_subject:
            val_windows.extend(wb.extract_windows_for_session(s))
    
    if not val_windows:
        print(f"No windows found for validation subject {val_subject}.")
        return

    # 3. Prepare DataLoader
    from src.data.dataset import MultimodalDataset
    from torch.utils.data import DataLoader
    
    val_dataset = MultimodalDataset(sessions, val_windows, config)
    val_loader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=2)

    # 4. Inference
    all_preds = []
    all_labels = []
    
    print("Running inference...")
    for batch in val_loader:
        labels = batch.pop("label")
        results = predictor.predict_batch(batch)
        all_preds.extend([r["prediction_id"] for r in results])
        all_labels.extend(labels.numpy())
    
    # 5. Compute Metrics
    metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
    print("\nEvaluation Results:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    
    # Save metrics
    with open(os.path.join(args.output_dir, f"metrics_{val_subject}.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    
    # 6. Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=predictor.class_names, 
                yticklabels=predictor.class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - Subject {val_subject}')
    plt.savefig(os.path.join(args.output_dir, f"cm_{val_subject}.png"))
    print(f"Results saved to {args.output_dir}")

if __name__ == "__main__":
    main()
