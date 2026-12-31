"""
Step 3: Adversarial Attack Generation

Implements evasion attacks against the NSL-KDD binary detector:

- Targeted FGSM (malicious -> Normal, target class 0), projected onto the traffic
  constraint set at every step.
- Targeted PGD (malicious -> Normal, target class 0) with the immutable-feature
  mask, the [0, 1] box and the epsilon ball enforced INSIDE the optimisation loop
  instead of as a post-hoc projection.
- Targeted Carlini & Wagner L2 (via IBM ART, one-hot target = Normal).
- A gradient-based generator (exploratory) that learns mutable-feature
  perturbations against a frozen detector. It has no discriminator and is NOT a
  GAN; it is reported separately and is not used to support any robustness claim.

Every attack returns adversarial examples that respect the traffic constraints:
the 90 immutable features are bitwise identical to the clean input and all
features stay in the scaler domain [0, 1].
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import CarliniL2Method

TARGET_CLASS_NORMAL = 0


def get_art_pytorch_classifier(model: nn.Module, input_dim: int, num_classes: int = 2):
    """Wrap a PyTorch model into an IBM ART PyTorchClassifier (used for C&W)."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    classifier = PyTorchClassifier(
        model=model,
        clip_values=(0.0, 1.0),
        loss=loss_fn,
        optimizer=optimizer,
        input_shape=(input_dim,),
        nb_classes=num_classes,
    )
    return classifier


def apply_traffic_constraints(x_adv: np.ndarray, x_clean: np.ndarray, mutable_mask: np.ndarray) -> np.ndarray:
    """
    Project adversarial samples back onto the traffic constraint set:
    - Immutable features (mask == 0) are strictly restored to their clean values.
    - Mutable features are clipped to [0, 1].
    """
    x_valid = np.clip(np.copy(x_adv), 0.0, 1.0)
    immutable_indices = np.where(np.asarray(mutable_mask) == 0)[0]
    x_valid[:, immutable_indices] = x_clean[:, immutable_indices]
    return x_valid


def _mask_tensor(mutable_mask: np.ndarray, device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(mutable_mask), dtype=torch.float32, device=device).unsqueeze(0)


def project_constraints(x_adv: torch.Tensor, x_clean: torch.Tensor, mutable_mask: torch.Tensor,
                        eps: float = None, realisable=None) -> torch.Tensor:
    """
    In-loop projection onto the valid traffic set.

    1. Enforce the float32 feature domain [0, 1].
    2. Enforce the L_inf ball around the clean input (if eps is given).
    3. Restore every immutable feature to its clean value.
    4. If `realisable` (a `RealisabilityProjection`) is given, round byte/count
       fields to non-negative integers in raw units and clip rate fields to [0, 1],
       so the result is a feature vector an actual packet could carry. Rounding can
       move a value by at most half a raw unit, which is at most
       0.5 / scaler_range in scaled space (documented; see tests/test_masking.py).
    """
    x = torch.clamp(x_adv, 0.0, 1.0)
    if eps is not None:
        delta = torch.clamp(x - x_clean, -eps, eps)
        x = torch.clamp(x_clean + delta, 0.0, 1.0)
    x = mutable_mask * x + (1.0 - mutable_mask) * x_clean
    if realisable is not None:
        x = realisable.torch_project(x)
    return x


def _forward_logits(model, x, input_transform):
    x_in = input_transform(x) if input_transform is not None else x
    return model(x_in)


def _targeted_grad(model, x_adv, target_class, input_transform, eot_samples: int = 1):
    """
    Gradient of the targeted evasion loss with respect to the adversarial input.

    With `eot_samples > 1` the gradient is averaged over independent draws of a
    stochastic input transform (expectation-over-transformation, EOT), e.g. a
    quantiser with random dither. This prevents a defense from hiding behind a
    zero-gradient transformation.
    """
    target = torch.full((x_adv.shape[0],), int(target_class), dtype=torch.long, device=x_adv.device)
    grad = None
    draws = max(1, int(eot_samples))
    for _ in range(draws):
        logits = _forward_logits(model, x_adv, input_transform)
        loss = F.cross_entropy(logits, target)
        g = torch.autograd.grad(loss, x_adv)[0]
        grad = g if grad is None else grad + g
    return grad / draws


def generate_fgsm_attacks(model, x_clean: np.ndarray, y: np.ndarray, eps_list, mutable_mask: np.ndarray,
                          device="cpu", target_class: int = TARGET_CLASS_NORMAL, targeted: bool = True,
                          input_transform=None, batch_size: int = 256, realisable=None,
                          eot_samples: int = 1):
    """
    Targeted single-step FGSM: move the input along the negative gradient of the
    loss for the target (Normal) class, then project onto the traffic constraints.
    """
    model.eval()
    device = torch.device(device)
    mask_t = _mask_tensor(mutable_mask, device)
    x_clean_t = torch.as_tensor(x_clean, dtype=torch.float32, device=device)
    n = x_clean_t.shape[0]
    results = {}

    for eps in eps_list:
        x_adv_batches = []
        for start in range(0, n, batch_size):
            xb = x_clean_t[start:start + batch_size]
            x_adv = xb.clone().detach().requires_grad_(True)
            grad = _targeted_grad(model, x_adv, target_class, input_transform, eot_samples)
            # Targeted: descend the target-class loss.
            step = -eps * grad.sign() if targeted else eps * grad.sign()
            x_adv = (x_adv.detach() + step)
            x_adv = project_constraints(x_adv, xb, mask_t, eps=eps, realisable=realisable)
            x_adv_batches.append(x_adv.detach())
        results[f"fgsm_eps_{eps}"] = torch.cat(x_adv_batches, dim=0).cpu().numpy()
    return results


def generate_pgd_attacks(model, x_clean: np.ndarray, y: np.ndarray, eps_list, mutable_mask: np.ndarray,
                         max_iter: int = 10, device="cpu", target_class: int = TARGET_CLASS_NORMAL,
                         targeted: bool = True, input_transform=None, batch_size: int = 256,
                         random_start: bool = True, seed: int = 42, realisable=None,
                         eot_samples: int = 1):
    """
    Targeted PGD with in-loop constraint projection.

    Each iteration: compute the gradient of the target-class loss, take a sign
    step, then (inside the loop) clip to the [0, 1] box, project back into the
    eps-ball around the clean input and restore the 90 immutable features.
    """
    model.eval()
    device = torch.device(device)
    mask_t = _mask_tensor(mutable_mask, device)
    x_clean_t = torch.as_tensor(x_clean, dtype=torch.float32, device=device)
    n = x_clean_t.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    results = {}

    for eps in eps_list:
        eps_step = eps / 4.0
        x_adv_batches = []
        for start in range(0, n, batch_size):
            xb = x_clean_t[start:start + batch_size]
            if random_start:
                noise = torch.empty_like(xb).uniform_(-eps, eps, generator=gen).to(device)
                x_adv = project_constraints(xb + noise * mask_t, xb, mask_t, eps=eps, realisable=realisable)
            else:
                x_adv = xb.clone()
            x_adv = x_adv.detach().requires_grad_(True)

            for _ in range(max_iter):
                grad = _targeted_grad(model, x_adv, target_class, input_transform, eot_samples)
                x_adv = x_adv.detach() - eps_step * grad.sign() if targeted else x_adv.detach() + eps_step * grad.sign()
                # In-loop projection: box + eps-ball + immutable restore (+ packet realisability).
                x_adv = project_constraints(x_adv, xb, mask_t, eps=eps,
                                            realisable=realisable).detach().requires_grad_(True)

            x_adv_batches.append(x_adv.detach())
        results[f"pgd_eps_{eps}"] = torch.cat(x_adv_batches, dim=0).cpu().numpy()
    return results


def generate_cw_l2_inloop(model, x_clean: np.ndarray, y: np.ndarray, mutable_mask: np.ndarray,
                          device="cpu", max_iter: int = 30, lr: float = 0.05, c: float = 10.0,
                          kappa: float = 0.0, eps: float = None, sample_size: int = 200,
                          batch_size: int = 64, target_class: int = TARGET_CLASS_NORMAL,
                          input_transform=None, realisable=None, seed: int = 42) -> dict:
    """
    Targeted Carlini & Wagner L2, optimised directly in PyTorch with the traffic
    constraints enforced INSIDE the optimisation loop.

    Parameterisation: x_adv = 0.5 * (tanh(w) + 1); Adam on w minimises
        ||x_adv - x||_2^2 + c * max(max_{j != target} z_j - z_target, -kappa)
    The L_inf cap is optional (`eps=None` gives the classic unbounded-L_inf C&W that
    only respects the [0, 1] feature domain, exactly like the ART C&W it replaces).
    After every step w is re-derived from the projected x_adv, so the box, the L_inf
    cap, the immutable features and (optionally) packet realisability hold at every
    iterate. This replaces the ART C&W path, which only projected after the fact.
    """
    model.eval()
    device = torch.device(device)
    torch.manual_seed(seed)
    mask_t = _mask_tensor(mutable_mask, device)

    n = min(int(sample_size), len(x_clean))
    sub_x = np.asarray(x_clean[:n], dtype=np.float32)
    sub_y = np.asarray(y[:n])
    x_all = torch.as_tensor(sub_x, dtype=torch.float32, device=device)

    outs = []
    for start in range(0, n, batch_size):
        xb = x_all[start:start + batch_size]
        w = nn.Parameter(torch.atanh(torch.clamp(2.0 * xb - 1.0, -1 + 1e-6, 1 - 1e-6)))
        opt = torch.optim.Adam([w], lr=lr)
        target = torch.full((len(xb),), int(target_class), dtype=torch.long, device=device)

        for _ in range(max_iter):
            opt.zero_grad()
            x_adv = project_constraints(0.5 * (torch.tanh(w) + 1.0), xb, mask_t, eps=eps, realisable=realisable)
            logits = _forward_logits(model, x_adv, input_transform)
            z_target = logits.gather(1, target.unsqueeze(1)).squeeze(1)
            other = logits.clone()
            other.scatter_(1, target.unsqueeze(1), -1e9)
            margin = other.max(dim=1).values - z_target
            f = torch.clamp(margin, min=-kappa)
            dist = ((x_adv - xb) ** 2).sum(dim=1)
            loss = (dist + c * f).sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                x_proj = project_constraints(0.5 * (torch.tanh(w) + 1.0), xb, mask_t, eps=eps,
                                             realisable=realisable)
                w.data = torch.atanh(torch.clamp(2.0 * x_proj - 1.0, -1 + 1e-6, 1 - 1e-6))
        with torch.no_grad():
            x_final = project_constraints(0.5 * (torch.tanh(w) + 1.0), xb, mask_t, eps=eps, realisable=realisable)
        outs.append(x_final.detach().cpu())

    x_adv_all = torch.cat(outs, dim=0).numpy()
    mean_l2 = float(np.linalg.norm(x_adv_all - sub_x, axis=1).mean())
    return {"cw_l2_inloop": x_adv_all, "clean_subset": sub_x, "y_subset": sub_y,
            "mean_l2_perturbation": mean_l2, "max_iter": int(max_iter),
            "eps": (float(eps) if eps is not None else None)}


def generate_random_noise_control(x_clean: np.ndarray, eps_list, mutable_mask: np.ndarray,
                                  seed: int = 42) -> dict:
    """
    Gaussian random-noise control.

    Applies zero-mean Gaussian noise with standard deviation equal to the attack
    epsilon on the mutable features only, then projects onto the valid traffic set.
    This is NOT an attack: it calibrates how much accuracy loss is attributable to
    generic perturbation rather than to a gradient-based evasion objective.
    """
    rng = np.random.default_rng(seed)
    x_clean = np.asarray(x_clean, dtype=np.float32)
    mutable_idx = np.where(np.asarray(mutable_mask) == 1)[0]
    results = {}
    for eps in eps_list:
        noise = rng.normal(0.0, eps, size=(len(x_clean), len(mutable_idx)))
        x_noisy = np.copy(x_clean)
        x_noisy[:, mutable_idx] = x_clean[:, mutable_idx] + noise
        results[f"random_noise_sigma_{eps}"] = apply_traffic_constraints(x_noisy, x_clean, mutable_mask)
    return results


def generate_cw_attacks(classifier, x_test: np.ndarray, y_test: np.ndarray, mutable_mask: np.ndarray,
                        max_iter: int = 10, sample_size: int = 200,
                        target_class: int = TARGET_CLASS_NORMAL) -> dict:
    """
    Targeted Carlini & Wagner (C&W L2) attack on a subset, via IBM ART.

    `y_test` is converted to a one-hot encoding of the Normal class, so C&W looks
    for the *minimum* L2 perturbation that flips the sample to Normal rather than
    any misclassification.
    """
    sample_size = min(sample_size, len(x_test))
    sub_x = np.asarray(x_test[:sample_size], dtype=np.float32)
    sub_y = np.asarray(y_test[:sample_size])

    attack = CarliniL2Method(
        classifier=classifier,
        confidence=0.8,
        targeted=True,
        max_iter=max_iter,
        batch_size=32,
        verbose=False,
    )
    target_one_hot = np.zeros((len(sub_x), 2), dtype=np.float32)
    target_one_hot[:, target_class] = 1.0
    x_adv = attack.generate(x=sub_x, y=target_one_hot)
    x_adv_valid = apply_traffic_constraints(x_adv, sub_x, mutable_mask)
    return {"cw_l2": x_adv_valid, "clean_subset": sub_x, "y_subset": sub_y}


class PerturbationGenerator(nn.Module):
    """
    Gradient-based perturbation generator for mutable features.

    Note: this is a generator trained against a frozen detector. There is no
    discriminator, so this is not a GAN; results are labelled
    'gradient-based generator (exploratory)'.
    """

    def __init__(self, noise_dim: int, num_mutable: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim + num_mutable, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_mutable),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor, original_mutable: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, original_mutable], dim=1))


def train_and_generate_gradient_generator(model, x_malicious: np.ndarray, mutable_mask: np.ndarray,
                                          epochs: int = 8, noise_dim: int = 16, device="cpu",
                                          seed: int = 42) -> dict:
    """
    Train the (exploratory) gradient-based generator to turn malicious traffic into
    samples the frozen detector scores as Normal.
    """
    device = torch.device(device)
    torch.manual_seed(seed)
    mutable_indices = np.where(np.asarray(mutable_mask) == 1)[0]
    num_mutable = len(mutable_indices)

    generator = PerturbationGenerator(noise_dim=noise_dim, num_mutable=num_mutable).to(device)
    optimizer = torch.optim.Adam(generator.parameters(), lr=1e-3)
    model.eval().to(device)

    x_tensor = torch.tensor(np.asarray(x_malicious), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_tensor),
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    for _ in range(epochs):
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            bs = batch_x.size(0)
            z = torch.randn(bs, noise_dim, device=device)
            adv_batch = batch_x.clone()
            adv_batch[:, mutable_indices] = generator(z, batch_x[:, mutable_indices])
            logits = model(adv_batch)
            target_normal = torch.zeros(bs, dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, target_normal)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    generator.eval()
    with torch.no_grad():
        x_mal_tensor = torch.tensor(np.asarray(x_malicious), dtype=torch.float32, device=device)
        z = torch.randn(len(x_malicious), noise_dim, device=device)
        adv = x_mal_tensor.clone()
        adv[:, mutable_indices] = generator(z, x_mal_tensor[:, mutable_indices])
        x_adv_np = adv.cpu().numpy()

    x_adv_valid = apply_traffic_constraints(x_adv_np, x_malicious, mutable_mask)
    return {"gradient_generator": x_adv_valid}


# Backwards-compatible alias for older scripts / notebooks.
train_and_generate_ids_gan = train_and_generate_gradient_generator
