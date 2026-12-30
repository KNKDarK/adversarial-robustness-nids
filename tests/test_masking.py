"""Constrained attacks must preserve the 90 immutable features bitwise."""

import numpy as np
import torch

from src.attacks.generate_attacks import (
    apply_traffic_constraints,
    generate_fgsm_attacks,
    generate_pgd_attacks,
    generate_random_noise_control,
)
from src.models.architectures import DNNModel
from src.utils.seeding import set_seed

N_SAMPLES = 64
INPUT_DIM = 122
N_MUTABLE = 32
EPS = 0.1


def _fixture():
    set_seed(3)
    rng = np.random.default_rng(3)
    x = rng.random((N_SAMPLES, INPUT_DIM)).astype(np.float32)
    mask = np.zeros(INPUT_DIM, dtype=np.float32)
    mask[:N_MUTABLE] = 1.0  # 32 mutable, 90 immutable
    model = DNNModel(input_dim=INPUT_DIM, num_classes=2).eval()
    return model, x, mask


def _assert_constraints(x_clean, x_adv, mask, eps):
    mutable_idx = np.where(mask == 1)[0]
    immutable_idx = np.where(mask == 0)[0]
    # bitwise identical immutable features
    assert np.array_equal(x_adv[:, immutable_idx], x_clean[:, immutable_idx])
    # valid feature domain
    assert x_adv.min() >= 0.0 and x_adv.max() <= 1.0
    # L_inf ball
    delta = np.abs(x_adv[:, mutable_idx] - x_clean[:, mutable_idx]).max()
    assert delta <= eps + 1e-6


def test_pgd_in_loop_projection_preserves_immutable_features():
    model, x, mask = _fixture()
    y = np.ones(N_SAMPLES, dtype=np.int64)
    adv = generate_pgd_attacks(model, x, y, [EPS], mask, max_iter=5, device="cpu", seed=0)
    x_adv = adv[f"pgd_eps_{EPS}"]
    _assert_constraints(x, x_adv, mask, EPS)
    # the perturbation must actually change something on mutable features
    assert np.abs(x_adv - x).sum() > 0


def test_fgsm_projection_preserves_immutable_features():
    model, x, mask = _fixture()
    y = np.ones(N_SAMPLES, dtype=np.int64)
    adv = generate_fgsm_attacks(model, x, y, [EPS], mask, device="cpu")
    x_adv = adv[f"fgsm_eps_{EPS}"]
    _assert_constraints(x, x_adv, mask, EPS)


def test_random_noise_control_preserves_immutable_features():
    _, x, mask = _fixture()
    noise = generate_random_noise_control(x, [0.05], mask, seed=0)
    x_noisy = noise["random_noise_sigma_0.05"]
    immutable_idx = np.where(mask == 0)[0]
    assert np.array_equal(x_noisy[:, immutable_idx], x[:, immutable_idx])
    assert x_noisy.min() >= 0.0 and x_noisy.max() <= 1.0


def test_posthoc_projection_helper():
    _, x, mask = _fixture()
    x_adv = np.clip(x + 0.3, 0.0, 1.0)
    projected = apply_traffic_constraints(x_adv, x, mask)
    immutable_idx = np.where(mask == 0)[0]
    assert np.array_equal(projected[:, immutable_idx], x[:, immutable_idx])
