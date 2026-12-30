"""The corrected ASR definition and the legacy FNR must agree with hand-computed values."""

import numpy as np

from src.evaluation.evaluate_pipeline import compute_metrics, compute_evasion_metrics


def _synthetic_case():
    # 100 attack samples: 80 detected on clean input, 20 already missed.
    # Of the 80 eligible, 40 flip to Normal under attack.
    y_true = np.array([1] * 100 + [0] * 50)
    clean_pred = np.array([1] * 80 + [0] * 20 + [0] * 50)
    adv_pred = np.array([1] * 40 + [0] * 40 + [0] * 20 + [0] * 50)
    return y_true, clean_pred, adv_pred


def test_asr_is_conditional_on_clean_detections():
    y_true, clean_pred, adv_pred = _synthetic_case()
    m = compute_evasion_metrics(y_true, clean_pred, adv_pred)

    assert m["n_eligible"] == 80
    assert m["n_flipped"] == 40
    assert m["asr"] == 0.5
    assert m["attack_success_rate_percent"] == 50.0


def test_legacy_fnr_is_reported_separately():
    y_true, clean_pred, adv_pred = _synthetic_case()
    m = compute_evasion_metrics(y_true, clean_pred, adv_pred)

    # 60 of the 100 attack samples are labelled Normal after the attack
    # (40 flipped + 20 already missed on clean input).
    assert m["fnr"] == 0.6
    assert m["evasion_rate_percent"] == 60.0
    assert m["fnr"] != m["asr"]
    assert m["clean_recall"] == 0.8
    assert m["robust_recall"] == 0.4
    assert m["fpr_clean"] == 0.0
    assert m["fpr_adv"] == 0.0


def test_compute_metrics_keeps_fnr_key():
    y_true = np.array([1, 1, 1, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 1, 0, 1])
    m = compute_metrics(y_true, y_pred)
    assert m["fnr"] == 0.5
    assert m["fpr"] == 0.5
    assert m["recall"] == 0.5


def test_asr_zero_when_nothing_eligible():
    y_true = np.array([1, 1, 0])
    clean_pred = np.array([0, 0, 0])
    adv_pred = np.array([0, 0, 1])
    m = compute_evasion_metrics(y_true, clean_pred, adv_pred)
    assert m["n_eligible"] == 0
    assert m["n_flipped"] == 0
    assert m["asr"] == 0.0
