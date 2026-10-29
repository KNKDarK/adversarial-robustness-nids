"""
Step 5: Hybrid Defense Integration
Combines:
1. Adversarial Training (AT):
   - Augments clean training data with multi-epsilon adversarial perturbations (FGSM & PGD)
   - Retrains the baseline neural architectures on this robust manifold.
2. Gradient Masking (GM):
   - Input Feature Quantization / Discretization: Blunts gradient flow for numerical packet stats.
   - Temperature-Scaled Defensive Distillation: Smooths softmax probability landscape, reducing
     gradient magnitude and preventing white-box gradient exploitation.
"""

import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


class DefensiveInputSanitizer:
    """
    Gradient Masking Layer 1: Input Quantization & Feature Stabilization.
    Reduces continuous precision to eliminate micro-perturbations injected by gradient attacks.
    """
    def __init__(self, step_size: float = 0.05):
        self.step_size = step_size

    def sanitize_np(self, x: np.ndarray, mutable_mask: np.ndarray) -> np.ndarray:
        x_san = np.copy(x)
        mutable_idx = np.where(mutable_mask == 1)[0]
        # Quantize mutable continuous features to nearest step_size
        x_san[:, mutable_idx] = np.round(x_san[:, mutable_idx] / self.step_size) * self.step_size
        return np.clip(x_san, 0.0, 1.0)

    def sanitize_torch(self, x: torch.Tensor, mutable_mask: torch.Tensor) -> torch.Tensor:
        x_san = x.clone()
        mutable_idx = (mutable_mask == 1).nonzero(as_tuple=True)[0]
        x_san[:, mutable_idx] = torch.round(x_san[:, mutable_idx] / self.step_size) * self.step_size
        return torch.clamp(x_san, 0.0, 1.0)


class DistilledModel(nn.Module):
    """
    Gradient Masking Layer 2: Temperature-Scaled Network.
    At training/inference, temperature T smooths logits and suppresses gradient exploitability.
    """
    def __init__(self, base_model: nn.Module, temperature: float = 5.0):
        super(DistilledModel, self).__init__()
        self.base_model = base_model
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.base_model(x)
        return logits / self.temperature


def train_adversarial_hybrid(
    model: nn.Module,
    X_train_clean: np.ndarray,
    y_train_clean: np.ndarray,
    X_train_adv: np.ndarray,
    mutable_mask: np.ndarray,
    device: torch.device,
    epochs: int = 8,
    lr: float = 1e-3,
    temperature: float = 5.0
):
    """
    Trains the Hybrid Defense model:
    - Combines 50% clean and 50% adversarial training data.
    - Applies defensive input sanitizer to sanitize adversarial inputs.
    - Trains with temperature scaling for gradient masking.
    """
    sanitizer = DefensiveInputSanitizer(step_size=0.05)
    
    # Sanitize inputs
    X_train_adv_san = sanitizer.sanitize_np(X_train_adv, mutable_mask)
    
    # Concatenate clean and adversarial datasets
    X_combined = np.vstack([X_train_clean, X_train_adv_san]).astype(np.float32)
    y_combined = np.concatenate([y_train_clean, y_train_clean]).astype(np.int64)
    
    # Shuffle
    perm = np.random.permutation(len(X_combined))
    X_combined, y_combined = X_combined[perm], y_combined[perm]
    
    dataset = TensorDataset(torch.from_numpy(X_combined), torch.from_numpy(y_combined))
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    
    distilled_model = DistilledModel(copy.deepcopy(model), temperature=temperature).to(device)
    optimizer = torch.optim.Adam(distilled_model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    print(f"Retraining Model with Hybrid Defense on {len(X_combined)} samples (Clean + Adv)...")
    distilled_model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for x_b, y_b in loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            out = distilled_model(x_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_b)
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {total_loss / len(X_combined):.4f}")
        
    return distilled_model
