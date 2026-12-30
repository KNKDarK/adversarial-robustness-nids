"""
True teacher -> student soft-label distillation (optional defense).

This is the standard defensive-distillation recipe (Papernot et al., 2016):
train a teacher, then train a student of the same architecture on the teacher's
temperature-smoothed softmax outputs. Unlike `TemperatureScaledModel` (which only
rescales the logits of one network), this actually transfers knowledge into a
second model.

It is implemented as a separate, opt-in option because defensive distillation is
known not to provide meaningful robustness against adaptive attacks; the pipeline
therefore reports it separately and evaluates it adaptively.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


def train_distilled_student(teacher: nn.Module, student: nn.Module, X_train: np.ndarray,
                            y_train: np.ndarray, device, temperature: float = 5.0,
                            alpha: float = 0.5, epochs: int = 6, lr: float = 1e-3,
                            seed: int = 42, batch_size: int = 256) -> nn.Module:
    """
    Train `student` on a convex combination of hard labels and teacher soft labels.

    loss = alpha * CE(student(x), y) + (1 - alpha) * T^2 * KL(teacher_soft || student_soft)
    """
    device = torch.device(device)
    teacher = copy.deepcopy(teacher).to(device).eval()
    student = copy.deepcopy(student).to(device)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train.astype(np.float32)), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)

    print(f"Distilling student from teacher on {len(X_train)} samples (T={temperature})...")
    for epoch in range(epochs):
        total_loss = 0.0
        for x_b, y_b in loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            with torch.no_grad():
                teacher_soft = F.softmax(teacher(x_b) / temperature, dim=1)
            student_logits = student(x_b)
            hard = F.cross_entropy(student_logits, y_b)
            soft = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=1),
                teacher_soft,
                reduction="batchmean",
            ) * (temperature ** 2)
            loss = alpha * hard + (1.0 - alpha) * soft
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_b)
        print(f"Epoch [{epoch + 1}/{epochs}] Distillation loss: {total_loss / len(X_train):.4f}")

    student.eval()
    return student
