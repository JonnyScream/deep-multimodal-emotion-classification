import os
import random
import numpy as np
import torch
from typing import Dict, Any, Optional

def set_seed(seed: int = 42):
    """
    Set seeds across python random, numpy, and torch for strict reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def save_checkpoint(state: Dict[str, Any], filepath: str):
    """
    Saves model and optimizer state dictionary.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)

def load_checkpoint(filepath: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None, device: str = "cpu") -> Dict[str, Any]:
    """
    Loads checkpoint into model and optimizer.
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint
