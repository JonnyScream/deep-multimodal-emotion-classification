import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, List
from tqdm import tqdm
import numpy as np

from src.evaluation.metrics import compute_classification_metrics

class MultimodalTrainer:
    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        class_weights: Optional[torch.Tensor] = None
    ):
        self.model = model.to(device)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Training Hyperparameters
        self.lr = config.get("training", {}).get("lr", 1e-4)
        self.weight_decay = config.get("training", {}).get("weight_decay", 1e-5)
        self.epochs = config.get("training", {}).get("epochs", 50)
        self.grad_accum_steps = config.get("training", {}).get("gradient_accumulation_steps", 1)
        self.use_amp = config.get("training", {}).get("mixed_precision", True)
        self.early_stopping_patience = config.get("training", {}).get("early_stopping_patience", 10)
        
        # Loss and Optimizer
        self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs)
        
        self.scaler = GradScaler(enabled=self.use_amp)
        
        self.best_val_f1 = 0.0
        self.patience_counter = 0
        self.output_dir = config.get("training", {}).get("output_dir", "./outputs")
        os.makedirs(self.output_dir, exist_ok=True)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Train]")
        self.optimizer.zero_grad()
        
        for i, batch in enumerate(pbar):
            # Move batch to device
            inputs = {k: v.to(self.device) for k, v in batch.items() if k != "label"}
            labels = batch["label"].to(self.device)
            
            with autocast(enabled=self.use_amp):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss = loss / self.grad_accum_steps
            
            self.scaler.scale(loss).backward()
            
            if (i + 1) % self.grad_accum_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
            
            total_loss += loss.item() * self.grad_accum_steps
            
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({"loss": total_loss / (i + 1)})

        metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
        metrics["loss"] = total_loss / len(self.train_loader)
        return metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.val_loader, desc="[Validation]")
        for i, batch in enumerate(pbar):
            inputs = {k: v.to(self.device) for k, v in batch.items() if k != "label"}
            labels = batch["label"].to(self.device)
            
            with autocast(enabled=self.use_amp):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({"loss": total_loss / (i + 1)})

        metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
        metrics["loss"] = total_loss / len(self.val_loader)
        return metrics

    def fit(self):
        print(f"Starting training for {self.epochs} epochs on {self.device}...")
        
        for epoch in range(self.epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()
            
            self.scheduler.step()
            
            print(f"Epoch {epoch+1}: Train Loss: {train_metrics['loss']:.4f}, Val Loss: {val_metrics['loss']:.4f}, Val Macro-F1: {val_metrics['macro_f1']:.4f}, Val Bal-Acc: {val_metrics['balanced_accuracy']:.4f}")
            
            # Save best model
            if val_metrics["macro_f1"] > self.best_val_f1:
                self.best_val_f1 = val_metrics["macro_f1"]
                self.patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_f1': self.best_val_f1,
                    'config': self.config
                }, os.path.join(self.output_dir, "best_model.pt"))
                print(f"--> Saved new best model with Val Macro-F1: {self.best_val_f1:.4f}")
            else:
                self.patience_counter += 1
            
            if self.patience_counter >= self.early_stopping_patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break
        
        print("Training complete.")
