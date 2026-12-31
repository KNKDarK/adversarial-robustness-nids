"""Packet-realisability constraints: perturbed features must be values a packet can carry."""

import numpy as np
import torch

from src.attacks.generate_attacks import (
    generate_cw_l2_inloop,
    generate_fgsm_attacks,
    generate_pgd_attacks,
)
from src.models.architectures import DNNModel
from src.preprocessing.nsl_kdd import (
    NUMERICAL_COLS,
    RealisabilityProjection,
    build_field_kinds,
    build_mutable_mask,
)
from src.utils.seeding import set_seed
from sklearn.preprocessing import MinMaxScaler

N = 48
EPS = 0.1


def _fixture():
    set_seed(5)
    rng = np.random.default_rng(5)
    scaler = MinMaxScaler().fit(rng.random((500, len(NUMERICAL_COLS))) * np.array(
        [1000.0] * len(NUMERICAL_COLS)))
    feature_names = list(NUMERICAL_COLS) + [f"oh_{i}" for i in range(84)]
    mask = build_mutable_mask(feature_names, len(feature_names))
    projection = RealisabilityProjection(feature_names, mask, scaler)
    x = rng.random((N, len(feature_names))).astype(np.float32)
    model = DNNModel(input_dim=len(feature_names), num_classes=2).eval()
    return model, x, mask, projection


def test_field_kinds_cover_all_numeric_columns():
    kinds = build_field_kinds(list(NUMERICAL_COLS) + ["oh_0"])
    assert len(kinds) == len(NUMERICAL_COLS) + 1
    assert set(kinds[:-1]) == {"int", "rate", "binary"}
    assert kinds[-1] == "onehot"


def test_projection_makes_integer_fields_integral():
    _, x, _, projection = _fixture()
    assert projection.integer_violations(x) > 0  # random floats are not packet-valid
    projected = projection.project_np(x)
    assert projection.integer_violations(projected) == 0
    # rate fields stay in [0, 1]
    assert projected[:, projection.rate_idx].min() >= 0.0
    assert projected[:, projection.rate_idx].max() <= 1.0


def test_constrained_pgd_with_realisability():
    model, x, mask, projection = _fixture()
    y = np.ones(N, dtype=np.int64)
    adv = generate_pgd_attacks(model, x, y, [EPS], mask, max_iter=5, device="cpu", seed=0,
                               realisable=projection)[f"pgd_eps_{EPS}"]

    immutable = np.where(mask == 0)[0]
    assert np.array_equal(adv[:, immutable], x[:, immutable])   # untouched protocol fields
    assert adv.min() >= 0.0 and adv.max() <= 1.0
    assert projection.integer_violations(adv) == 0

    # Rounding to the packet's integer grid can move a value by at most half a raw
    # unit, i.e. at most 0.5 / range in scaled space.
    max_rounding = float(np.max(0.5 / projection.range_safe_[projection.int_idx]))
    delta = np.abs(adv - x).max()
    assert delta <= EPS + max_rounding + 1e-6


def test_fgsm_with_realisability():
    model, x, mask, projection = _fixture()
    y = np.ones(N, dtype=np.int64)
    adv = generate_fgsm_attacks(model, x, y, [EPS], mask, device="cpu",
                                realisable=projection)[f"fgsm_eps_{EPS}"]
    assert projection.integer_violations(adv) == 0
    assert np.array_equal(adv[:, np.where(mask == 0)[0]], x[:, np.where(mask == 0)[0]])


def test_inloop_cw_respects_constraints():
    model, x, mask, projection = _fixture()
    y = np.ones(N, dtype=np.int64)
    out = generate_cw_l2_inloop(model, x, y, mask, device="cpu", max_iter=8, eps=EPS,
                                sample_size=N, batch_size=16, seed=0, realisable=projection)
    adv = out["cw_l2_inloop"]
    assert adv.shape == x.shape
    assert np.array_equal(adv[:, np.where(mask == 0)[0]], x[:, np.where(mask == 0)[0]])
    assert adv.min() >= 0.0 and adv.max() <= 1.0
    assert projection.integer_violations(adv) == 0
    max_rounding = float(np.max(0.5 / projection.range_safe_[projection.int_idx]))
    assert np.abs(adv - x).max() <= EPS + max_rounding + 1e-6
    assert out["mean_l2_perturbation"] >= 0.0


def test_eot_dither_keeps_gradient_flow():
    from src.defenses.hybrid_defense import DefensiveInputSanitizer

    model, x, mask, _ = _fixture()
    sanitizer = DefensiveInputSanitizer(step_size=0.05)
    transform = sanitizer.as_torch_transform(mask, bpda=True, dither=True, seed=0)
    xb = torch.as_tensor(x[:8], dtype=torch.float32).requires_grad_(True)
    logits = model(transform(xb))
    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(8, dtype=torch.long))
    grad = torch.autograd.grad(loss, xb)[0]
    # the straight-through estimator must not produce an all-zero gradient
    assert torch.count_nonzero(grad).item() > 0

def test_decode_numeric_maps_reproducible_raw_fields():
    """The realisable attacks must decode to integral counters / bounded rates."""
    from src.attacks.generate_attacks import generate_pgd_attacks

    model, x, mask, projection = _fixture()
    y = np.ones(N, dtype=np.int64)
    out = generate_pgd_attacks(model, x, y, [EPS], mask, max_iter=6, batch_size=16,
                               seed=0, realisable=projection)
    raw = projection.decode_numeric(out[f"pgd_eps_{EPS}"])

    assert raw.shape == (N, len(projection.min_))
    counts = raw[:, projection.int_idx]
    # Tolerance: the scaled features are float32, so a decoded raw value carries
    # ~1e-5 raw-unit rounding error at ranges ~1e3 - far below one packet count.
    assert np.all(np.abs(counts - np.round(counts)) <= 1e-3)
    rates = raw[:, projection.rate_idx]
    if len(projection.rate_idx):
        lo = projection.min_[projection.rate_idx]
        hi = projection.max_[projection.rate_idx]
        assert np.all(rates >= lo - 1e-6) and np.all(rates <= hi + 1e-6)
