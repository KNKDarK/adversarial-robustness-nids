"""
Step 4 & Step 6: Robustness Evaluation and End-to-End Latency Benchmarking

Metrics
-------
- Clean metrics: accuracy, precision, recall, F1, FPR.
- `fnr` (kept for backward comparability): fraction of ALL attack samples that the
  model labels Normal. This is the number the project previously called "ASR".
- `attack_success_rate` (ASR, corrected definition): conditional evasion rate on
  the *eligible* set, i.e. attack samples that were correctly detected on the clean
  input. ASR = |detected on clean AND evaded after perturbation| / |detected on clean|.
  Samples already missed on clean input are not evidence of an attack succeeding.

Latency
-------
`benchmark_end_to_end_latency` times the full per-packet path:
preprocessing transform (scaler + one-hot encoder) -> optional sanitizer -> model
forward, single sample at a time, with warmup, median and p95 latency.
"""

import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score



def _safe_div(num, den) -> float:
    return float(num) / float(den) if den else 0.0


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Classification metrics plus the legacy unconditional FNR."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    malicious_idx = np.where(y_true == 1)[0]
    fnr = _safe_div(np.sum(y_pred[malicious_idx] == 0), len(malicious_idx))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(_safe_div(np.sum(y_pred[y_true == 0] == 1), np.sum(y_true == 0))),
        "fnr": float(fnr),
        "evasion_rate_percent": float(fnr * 100.0),
    }


def compute_evasion_metrics(y_true: np.ndarray, y_clean_pred: np.ndarray, y_adv_pred: np.ndarray) -> dict:
    """
    Robustness metrics for one adversarial example set.

    ASR is conditional on the clean-correct detections (eligible set):
        eligible = attack samples (y_true == 1) predicted Attack on the CLEAN input
        n_flipped = eligible samples predicted Normal on the ADVERSARIAL input
        ASR = n_flipped / n_eligible
    """
    y_true = np.asarray(y_true)
    y_clean_pred = np.asarray(y_clean_pred)
    y_adv_pred = np.asarray(y_adv_pred)

    attack_mask = y_true == 1
    benign_mask = y_true == 0
    eligible_mask = attack_mask & (y_clean_pred == 1)
    flipped_mask = eligible_mask & (y_adv_pred == 0)

    n_eligible = int(eligible_mask.sum())
    n_flipped = int(flipped_mask.sum())
    asr = _safe_div(n_flipped, n_eligible)

    # Legacy unconditional metric, kept for comparability with earlier reports.
    fnr = _safe_div(np.sum(y_adv_pred[attack_mask] == 0), int(attack_mask.sum()))

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_adv_pred)),
        "precision": float(precision_score(y_true, y_adv_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_adv_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_adv_pred, zero_division=0)),
        # Corrected ASR (conditional evasion)
        "asr": float(asr),
        "attack_success_rate_percent": float(asr * 100.0),
        "n_eligible": n_eligible,
        "n_flipped": n_flipped,
        # Recall / FPR on clean vs adversarial inputs
        "clean_recall": float(_safe_div(np.sum(y_clean_pred[attack_mask] == 1), int(attack_mask.sum()))),
        "robust_recall": float(_safe_div(np.sum(y_adv_pred[attack_mask] == 1), int(attack_mask.sum()))),
        "fpr_clean": float(_safe_div(np.sum(y_clean_pred[benign_mask] == 1), int(benign_mask.sum()))),
        "fpr_adv": float(_safe_div(np.sum(y_adv_pred[benign_mask] == 1), int(benign_mask.sum()))),
        # Legacy unconditional FNR (= 100 * fraction of attacks labelled Normal)
        "fnr": float(fnr),
        "evasion_rate_percent": float(fnr * 100.0),
    }
    return metrics


def _prepare_single_packet(raw_numeric, raw_categorical, scaler, encoder):
    """Run the fitted preprocessing transform on one raw packet (as an online NIDS would)."""
    num = np.asarray(raw_numeric, dtype=np.float64).reshape(1, -1)
    cat = np.asarray([[str(v) for v in raw_categorical]], dtype=object)
    scaled = np.clip(scaler.transform(num), 0.0, 1.0)
    encoded = encoder.transform(cat)
    return np.hstack([scaled, encoded]).astype(np.float32)


def benchmark_end_to_end_latency(model, raw_numeric: np.ndarray, raw_categorical: np.ndarray,
                                 scaler, encoder, mutable_mask: np.ndarray, sanitizer=None,
                                 warmup_runs: int = 50, measured_runs: int = 1000,
                                 num_threads: int = 1, preprocessor=None) -> dict:
    """
    Honest per-packet benchmark of the deployed inference path.

    Path: preprocessing transform (MinMaxScaler + OneHotEncoder, refitted-free) ->
    optional DefensiveInputSanitizer -> model forward pass.

    Warmup: `warmup_runs` un-timed iterations. Measurement: `measured_runs`
    single-packet iterations; median and p95 latency reported in ms.
    Throughput = measured_runs / total wall-clock time (samples/sec).
    """
    torch.set_num_threads(num_threads)
    model = model.to(torch.device("cpu"))
    model.eval()

    n_available = len(raw_numeric)
    if n_available == 0:
        raise ValueError("No raw packets available for the latency benchmark")

    def run_one(i: int):
        if preprocessor is None:
            x = _prepare_single_packet(raw_numeric[i], raw_categorical[i], scaler, encoder)
        else:
            # Vectorised (numpy) path: precomputed scaler statistics + one-hot lookup.
            x = np.asarray(preprocessor.transform(raw_numeric[i], raw_categorical[i]),
                           dtype=np.float32)[None, :]
        if sanitizer is not None:
            x = sanitizer.sanitize_np(x, mutable_mask)
        with torch.no_grad():
            model(torch.from_numpy(x))

    for i in range(warmup_runs):
        run_one(i % n_available)

    latencies = np.empty(measured_runs, dtype=np.float64)
    start_all = time.perf_counter()
    for i in range(measured_runs):
        idx = i % n_available
        t0 = time.perf_counter()
        run_one(idx)
        latencies[i] = (time.perf_counter() - t0) * 1000.0
    total_time = time.perf_counter() - start_all

    median_ms = float(np.median(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    mean_ms = float(np.mean(latencies))
    throughput = float(measured_runs / total_time) if total_time > 0 else 0.0

    return {
        "path": "preprocessing_transform+%smodel_forward" % ("sanitizer+" if sanitizer is not None else ""),
        "preprocessing_path": "sklearn_per_packet" if preprocessor is None else "fast_numpy",
        "includes_sanitizer": bool(sanitizer is not None),
        "num_threads": int(num_threads),
        "warmup_runs": int(warmup_runs),
        "measured_runs": int(measured_runs),
        "median_latency_ms": median_ms,
        "p95_latency_ms": p95_ms,
        "mean_latency_ms": mean_ms,
        "throughput_samples_per_sec": throughput,
        "meets_latency_target_50ms": bool(p95_ms < 50.0),
        "meets_throughput_target_1kpps": bool(throughput > 1000.0),
    }
