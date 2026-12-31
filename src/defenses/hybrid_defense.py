"""
Step 5: Defense components

1. Adversarial Training (AT)
   - Augments the (sanitized) clean training data with adversarial examples
     generated from the TRAIN split at several epsilons (FGSM + PGD).
   - Clean and adversarial halves are sanitized identically before training, so
     the model sees the same input distribution at train and test time.

2. Gradient Masking components (reported as such, not as robustness)
   - `DefensiveInputSanitizer`: quantises mutable features to a fixed step
     (gradient masking / input discretisation). It is evaluated adaptively with a
     straight-through estimator (BPDA) so the attacker can see through rounding.
   - `TemperatureScaledModel`: temperature scaling / calibration. It divides
     logits by a temperature fitted on the validation split. It does NOT change
     predictions and does NOT provide adversarial robustness; it is kept only as
     a calibration baseline. (The previous name `DistilledModel` was a misnomer:
     no teacher-student distillation happened there. Real soft-label distillation
     lives in `src/defenses/distillation.py`.)
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


class DefensiveInputSanitizer:
    """
    Input quantisation: rounds mutable features to the nearest `step_size`.

    Forward: x -> round(x / step) * step (clipped to [0, 1]).
    For white-box evaluation we expose `sanitize_torch_bpda`, which uses a
    straight-through estimator (round in forward, identity in backward) so that
    adaptive attacks are not blocked by a zero-gradient artefact of rounding.
    Immutable features are never modified.
    """

    def __init__(self, step_size: float = 0.05):
        self.step_size = float(step_size)

    def sanitize_np(self, x: np.ndarray, mutable_mask: np.ndarray) -> np.ndarray:
        x_san = np.copy(x)
        mutable_idx = np.where(np.asarray(mutable_mask) == 1)[0]
        x_san[:, mutable_idx] = np.round(x_san[:, mutable_idx] / self.step_size) * self.step_size
        return np.clip(x_san, 0.0, 1.0)

    def sanitize_torch(self, x: torch.Tensor, mutable_mask: torch.Tensor) -> torch.Tensor:
        x_san = x.clone()
        mutable_idx = (mutable_mask == 1).nonzero(as_tuple=True)[0]
        x_san[:, mutable_idx] = torch.round(x_san[:, mutable_idx] / self.step_size) * self.step_size
        return torch.clamp(x_san, 0.0, 1.0)

    def sanitize_torch_bpda(self, x: torch.Tensor, mutable_mask: torch.Tensor) -> torch.Tensor:
        """BPDA: quantise in the forward pass, pass gradients through unchanged."""
        x_san = x.clone()
        mutable_idx = (mutable_mask == 1).nonzero(as_tuple=True)[0]
        x_san[:, mutable_idx] = _RoundSTE.apply(x_san[:, mutable_idx], self.step_size)
        return torch.clamp(x_san, 0.0, 1.0)

    def sanitize_torch_eot(self, x: torch.Tensor, mutable_mask: torch.Tensor, generator=None) -> torch.Tensor:
        """
        Subtractive-dither quantiser for expectation-over-transformation (EOT).

        The forward pass quantises (x + u) and subtracts the dither u, giving a
        randomised transform whose expectation is close to the identity. Gradients
        pass straight through (STE). Used by the attacker to estimate the expected
        gradient through the deterministic quantiser evaluated at test time.
        """
        x_san = x.clone()
        mutable_idx = (mutable_mask == 1).nonzero(as_tuple=True)[0]
        u = (torch.rand((x.shape[0], len(mutable_idx)), generator=generator, device=x.device) - 0.5) * self.step_size
        x_san[:, mutable_idx] = _RoundSTE.apply(x_san[:, mutable_idx] + u, self.step_size) - u
        return torch.clamp(x_san, 0.0, 1.0)

    def as_torch_transform(self, mutable_mask: np.ndarray, bpda: bool = True, dither: bool = False,
                           seed: int = 42):
        """Return a callable usable as `input_transform` by the attack generators."""
        mask_t = torch.as_tensor(np.asarray(mutable_mask), dtype=torch.float32)
        generator = torch.Generator().manual_seed(int(seed))

        def transform(x: torch.Tensor) -> torch.Tensor:
            mask = mask_t.to(x.device)
            if dither:
                return self.sanitize_torch_eot(x, mask, generator=generator)
            fn = self.sanitize_torch_bpda if bpda else self.sanitize_torch
            return fn(x, mask)

        return transform


class _RoundSTE(torch.autograd.Function):
    """Differentiable rounding: round() forward, identity backward (BPDA)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, step: float) -> torch.Tensor:
        return torch.round(x / step) * step

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class TemperatureScaledModel(nn.Module):
    """
    Temperature scaling / calibration wrapper: logits / T.

    T is fitted on the validation split to minimise NLL. Because it is a monotone
    transformation of the logits, argmax predictions (and therefore every
    robustness metric) are identical to the base model's. It provides calibration,
    not adversarial robustness.
    """

    def __init__(self, base_model: nn.Module, temperature: float = 1.0):
        super().__init__()
        self.base_model = base_model
        self.temperature = float(temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x) / self.temperature

    def fit_temperature(self, X_val: np.ndarray, y_val: np.ndarray, device="cpu",
                        grid=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 10.0)) -> float:
        """Grid-search the temperature that minimises validation NLL."""
        device = torch.device(device)
        self.base_model.eval().to(device)
        x_t = torch.as_tensor(X_val, dtype=torch.float32, device=device)
        y_t = torch.as_tensor(y_val, dtype=torch.long, device=device)
        with torch.no_grad():
            logits = self.base_model(x_t)
        best_t, best_nll = 1.0, float("inf")
        for t in grid:
            nll = F.cross_entropy(logits / t, y_t).item()
            if nll < best_nll:
                best_t, best_nll = float(t), nll
        self.temperature = best_t
        return best_t


# Backwards-compatible alias (the old name described distillation that never happened).
DistilledModel = TemperatureScaledModel


def train_adversarial_hybrid(
    model: nn.Module,
    X_train_clean: np.ndarray,
    y_train_clean: np.ndarray,
    X_train_adv: list,
    mutable_mask: np.ndarray,
    device,
    epochs: int = 6,
    lr: float = 1e-3,
    sanitizer: DefensiveInputSanitizer = None,
    seed: int = 42,
    batch_size: int = 256,
) -> nn.Module:
    """
    Adversarial training on clean + multi-epsilon adversarial data.

    `X_train_adv` is a list of adversarial arrays generated from the TRAIN split.
    Clean and adversarial halves are sanitized identically with `sanitizer`
    (train/test consistency), then concatenated, shuffled with a seeded RNG and
    used to fine-tune `model`. Pass `sanitizer=None` for an unsanitized model.
    """
    if not isinstance(X_train_adv, (list, tuple)):
        X_train_adv = [X_train_adv]

    def _sanitize(x):
        # `sanitizer=None` means "no sanitization" (train/test distributions match).
        return x if sanitizer is None else sanitizer.sanitize_np(x, mutable_mask)

    X_parts = [_sanitize(X_train_clean)]
    y_parts = [y_train_clean]
    for x_adv in X_train_adv:
        X_parts.append(_sanitize(x_adv))
        y_parts.append(y_train_clean)

    X_combined = np.vstack(X_parts).astype(np.float32)
    y_combined = np.concatenate(y_parts).astype(np.int64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_combined))
    X_combined, y_combined = X_combined[perm], y_combined[perm]

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_combined), torch.from_numpy(y_combined)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    device = torch.device(device)
    model = copy.deepcopy(model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    print(f"Adversarial training on {len(X_combined)} samples "
          f"({len(X_parts)} groups: 1 clean + {len(X_parts) - 1} adversarial)...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for x_b, y_b in loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_b)
        print(f"Epoch [{epoch + 1}/{epochs}] Loss: {total_loss / len(X_combined):.4f}")

    model.eval()
    return model
