"""
Step 4 & Step 6: Robustness Evaluation and Real-Time Feasibility Benchmarking
Quantifies:
1. Clean Accuracy vs Adversarial Accuracy Drop
2. Evasion Rate: Proportion of malicious traffic classified as Normal
3. Attack Success Rate (ASR):
   ASR = (Number of successful evasions) / (Total malicious test samples) * 100%
4. Commodity CPU Latency Benchmark (Target: < 50ms per packet)
5. Throughput Benchmark (Target: > 1,000 packets per second / 1kpps)
"""

import time
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """Calculate Classification Metrics, Evasion Rate, and ASR."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Malicious mask: class 1 (Attack)
    malicious_idx = np.where(y_true == 1)[0]
    if len(malicious_idx) > 0:
        evaded_malicious = np.sum(y_pred[malicious_idx] == 0)
        evasion_rate = (evaded_malicious / len(malicious_idx)) * 100.0
        asr = evasion_rate
    else:
        evasion_rate, asr = 0.0, 0.0
        
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "evasion_rate_percent": float(evasion_rate),
        "attack_success_rate_percent": float(asr)
    }


def benchmark_cpu_feasibility(model, x_samples: np.ndarray, is_torch: bool = True, batch_size: int = 1, iterations: int = 1000):
    """
    Step 6 Feasibility Measurement:
    Simulates live packet arrival on a commodity CPU (batch_size=1 packet or streaming).
    Verifies:
    - Latency < 50ms
    - Throughput > 1,000 packets/sec (1kpps)
    """
    cpu_device = torch.device("cpu")
    if is_torch:
        model = model.to(cpu_device)
        model.eval()
        
    test_subset = x_samples[:iterations]
    if len(test_subset) < iterations:
        test_subset = np.tile(test_subset, (int(iterations / len(test_subset)) + 1, 1))[:iterations]
        
    # Warmup
    if is_torch:
        with torch.no_grad():
            dummy = torch.from_numpy(test_subset[:10]).float()
            _ = model(dummy)
            
    # Measure Single-Packet Latency
    single_packet_times = []
    for i in range(min(500, len(test_subset))):
        sample = test_subset[i:i+1]
        start_t = time.perf_counter()
        if is_torch:
            with torch.no_grad():
                _ = model(torch.from_numpy(sample).float())
        else:
            _ = model.predict(sample)
        single_packet_times.append(time.perf_counter() - start_t)
        
    avg_latency_ms = (np.mean(single_packet_times)) * 1000.0
    
    # Measure Bulk Stream Throughput (Packets Per Second)
    start_bulk = time.perf_counter()
    if is_torch:
        with torch.no_grad():
            t_data = torch.from_numpy(test_subset).float()
            _ = model(t_data)
    else:
        _ = model.predict(test_subset)
    total_bulk_time = time.perf_counter() - start_bulk
    throughput_pps = len(test_subset) / total_bulk_time if total_bulk_time > 0 else 0.0
    
    meets_latency = avg_latency_ms < 50.0
    meets_throughput = throughput_pps > 1000.0
    
    return {
        "avg_latency_ms": float(avg_latency_ms),
        "throughput_pps": float(throughput_pps),
        "meets_latency_target_50ms": bool(meets_latency),
        "meets_throughput_target_1kpps": bool(meets_throughput),
        "verdict": "PASSED" if (meets_latency and meets_throughput) else "FAILED"
    }
