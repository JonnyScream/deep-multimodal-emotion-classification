import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional, Union
import numpy as np

from src.models.multimodal_classifier import MultimodalClassifier

class MultimodalPredictor:
    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.config = checkpoint["config"]
        
        # Instantiate model from config
        self.model = MultimodalClassifier(self.config)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        
        self.class_names = ["Rest", "Positive", "Neutral", "Disgust"]

    @torch.no_grad()
    def predict(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Runs inference on a single multimodal window.
        Inputs: Dict of tensors for each active modality.
        """
        # Move inputs to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Add batch dimension if missing
        for k in inputs:
            if inputs[k].ndim == (3 if k == 'eeg' or k == 'fnirs' else 4): # [T, C, H, W] or [T, C]
                inputs[k] = inputs[k].unsqueeze(0)
        
        outputs = self.model(inputs)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        
        return {
            "prediction": self.class_names[pred_idx],
            "prediction_id": pred_idx,
            "probabilities": probs.squeeze(0).cpu().numpy().tolist(),
            "confidence": probs[0, pred_idx].item()
        }

    @torch.no_grad()
    def predict_batch(self, batch_inputs: Dict[str, torch.Tensor]) -> List[Dict[str, Any]]:
        """
        Runs inference on a batch of multimodal windows.
        """
        batch_inputs = {k: v.to(self.device) for k, v in batch_inputs.items()}
        
        outputs = self.model(batch_inputs)
        probs = torch.softmax(outputs, dim=1)
        pred_indices = torch.argmax(probs, dim=1).cpu().numpy()
        
        results = []
        for i in range(len(pred_indices)):
            results.append({
                "prediction": self.class_names[pred_indices[i]],
                "prediction_id": int(pred_indices[i]),
                "probabilities": probs[i].cpu().numpy().tolist(),
                "confidence": probs[i, pred_indices[i]].item()
            })
        return results
