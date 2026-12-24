import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, classification_report
from typing import Dict, Any

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Compute Balanced Accuracy, Macro-F1, Confusion Matrix, and detailed classification report.
    """
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    conf_matrix = confusion_matrix(y_true, y_pred).tolist()
    
    metrics = {
        "balanced_accuracy": float(balanced_acc),
        "macro_f1": float(macro_f1),
        "confusion_matrix": conf_matrix,
    }
    return metrics

def print_evaluation_report(y_true: np.ndarray, y_pred: np.ndarray, target_names: list = None) -> str:
    """
    Print classification report string.
    """
    target_names = target_names or ["Rest", "Positive", "Neutral", "Disgust"]
    report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    return report
