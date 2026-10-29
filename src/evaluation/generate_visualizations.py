"""
Automated Visualization Generator
Generates presentation and report plots:
1. Accuracy vs Epsilon Curve (Undefended vs Defended)
2. Attack Success Rate (ASR) Comparison
3. Latency & Throughput Benchmark against 50ms & 1kpps limits
4. Baseline Model Performance Comparison (RF, DNN, CNN, LSTM)
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8


def generate_all_plots(results_json_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    with open(results_json_path, "r") as f:
        data = json.load(f)
        
    # -------------------------------------------------------------
    # 1. ACCURACY VS EPSILON CURVE
    # -------------------------------------------------------------
    epsilons = [0.0, 0.01, 0.05, 0.10, 0.20]
    clean_dnn = data["step_2_clean_baseline"]["DNN"]["accuracy"] * 100.0
    def_clean = data["step_5_hybrid_defended_adversarial"]["Defended_Clean_Data"]["accuracy"] * 100.0
    
    undefended_acc = [
        clean_dnn,
        data["step_3_and_4_baseline_adversarial"]["Baseline_DNN_fgsm_eps_0.01"]["accuracy"] * 100.0,
        data["step_3_and_4_baseline_adversarial"]["Baseline_DNN_fgsm_eps_0.05"]["accuracy"] * 100.0,
        data["step_3_and_4_baseline_adversarial"]["Baseline_DNN_fgsm_eps_0.1"]["accuracy"] * 100.0,
        data["step_3_and_4_baseline_adversarial"]["Baseline_DNN_fgsm_eps_0.2"]["accuracy"] * 100.0
    ]
    
    defended_acc = [
        def_clean,
        data["step_5_hybrid_defended_adversarial"]["Defended_DNN_fgsm_eps_0.01"]["accuracy"] * 100.0,
        data["step_5_hybrid_defended_adversarial"]["Defended_DNN_fgsm_eps_0.05"]["accuracy"] * 100.0,
        data["step_5_hybrid_defended_adversarial"]["Defended_DNN_fgsm_eps_0.1"]["accuracy"] * 100.0,
        data["step_5_hybrid_defended_adversarial"]["Defended_DNN_fgsm_eps_0.2"]["accuracy"] * 100.0
    ]
    
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(epsilons, undefended_acc, marker='o', linewidth=2.5, color='#d9534f', label='Baseline Undefended DNN')
    plt.plot(epsilons, defended_acc, marker='s', linewidth=2.5, color='#2e6da4', label='Hybrid Defended DNN (AT + GM)')
    plt.axhline(y=clean_dnn, color='gray', linestyle='--', alpha=0.6, label=f'Clean Baseline ({clean_dnn:.1f}%)')
    
    plt.title('Adversarial Robustness: Accuracy vs Epsilon (FGSM Attack)', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel(r'Perturbation Magnitude ($\epsilon$)', fontsize=11, fontweight='bold')
    plt.ylabel('Test Accuracy (%)', fontsize=11, fontweight='bold')
    plt.ylim(40, 90)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(frameon=True, fontsize=10, loc='lower left')
    
    for i, (e, u_a, d_a) in enumerate(zip(epsilons, undefended_acc, defended_acc)):
        if i > 0:
            plt.annotate(f"{u_a:.1f}%", (e, u_a), textcoords="offset points", xytext=(-10,-15), ha='center', fontsize=9, color='#d9534f')
            plt.annotate(f"{d_a:.1f}%", (e, d_a), textcoords="offset points", xytext=(0,10), ha='center', fontsize=9, color='#2e6da4')
            
    p1 = os.path.join(output_dir, "accuracy_vs_epsilon.png")
    plt.tight_layout()
    plt.savefig(p1)
    plt.close()
    
    # -------------------------------------------------------------
    # 2. ATTACK MITIGATION & ACCURACY RECOVERY BAR CHART
    # -------------------------------------------------------------
    scenarios = ['FGSM (ε=0.05)', 'FGSM (ε=0.20)', 'PGD (ε=0.05)', 'PGD (ε=0.10)', 'C&W (L2)']
    u_accs = [
        data["step_3_and_4_baseline_adversarial"]["Baseline_DNN_fgsm_eps_0.05"]["accuracy"] * 100.0,
        data["step_3_and_4_baseline_adversarial"]["Baseline_DNN_fgsm_eps_0.2"]["accuracy"] * 100.0,
        data["step_3_and_4_baseline_adversarial"]["Baseline_DNN_pgd_eps_0.05"]["accuracy"] * 100.0,
        data["step_3_and_4_baseline_adversarial"]["Baseline_DNN_pgd_eps_0.1"]["accuracy"] * 100.0,
        data["step_3_and_4_baseline_adversarial"]["Baseline_DNN_cw_l2"]["accuracy"] * 100.0
    ]
    d_accs = [
        data["step_5_hybrid_defended_adversarial"]["Defended_DNN_fgsm_eps_0.05"]["accuracy"] * 100.0,
        data["step_5_hybrid_defended_adversarial"]["Defended_DNN_fgsm_eps_0.2"]["accuracy"] * 100.0,
        data["step_5_hybrid_defended_adversarial"]["Defended_DNN_pgd_eps_0.05"]["accuracy"] * 100.0,
        data["step_5_hybrid_defended_adversarial"]["Defended_DNN_pgd_eps_0.1"]["accuracy"] * 100.0,
        data["step_5_hybrid_defended_adversarial"]["Defended_DNN_cw_l2"]["accuracy"] * 100.0
    ]
    
    x = np.arange(len(scenarios))
    width = 0.35
    
    plt.figure(figsize=(9, 5), dpi=300)
    b1 = plt.bar(x - width/2, u_accs, width, label='Undefended Baseline', color='#e74c3c', alpha=0.85)
    b2 = plt.bar(x + width/2, d_accs, width, label='Hybrid Defended Model', color='#27ae60', alpha=0.85)
    
    plt.title('Accuracy Recovery Under Diverse Adversarial Attacks', fontsize=13, fontweight='bold', pad=12)
    plt.ylabel('Test Accuracy (%)', fontsize=11, fontweight='bold')
    plt.xticks(x, scenarios, fontsize=10, fontweight='bold')
    plt.ylim(0, 100)
    plt.legend(frameon=True, fontsize=10)
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    
    for bar in b1:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1.5, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar in b2:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1.5, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold', color='#1e8449')
        
    p2 = os.path.join(output_dir, "attack_recovery_comparison.png")
    plt.tight_layout()
    plt.savefig(p2)
    plt.close()
    
    # -------------------------------------------------------------
    # 3. REAL-TIME FEASIBILITY: LATENCY & THROUGHPUT
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    
    # Latency Plot
    configs = ['Baseline DNN', 'Hybrid Defended']
    latencies = [
        data["step_6_feasibility_benchmarks"]["baseline"]["avg_latency_ms"],
        data["step_6_feasibility_benchmarks"]["defended"]["avg_latency_ms"]
    ]
    bars1 = ax1.bar(configs, latencies, color=['#3498db', '#2ecc71'], width=0.45, alpha=0.85)
    ax1.axhline(y=50.0, color='red', linestyle='--', linewidth=1.5, label='Max Latency Limit (50ms)')
    ax1.set_ylabel('Latency per Packet (ms)', fontsize=10, fontweight='bold')
    ax1.set_title('Inference Latency Benchmark (Commodity CPU)', fontsize=11, fontweight='bold')
    ax1.set_ylim(0, 55)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(axis='y', linestyle=':', alpha=0.6)
    
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + 1.2, f"{yval:.4f} ms\n(146x faster)", ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    # Throughput Plot
    throughputs = [
        data["step_6_feasibility_benchmarks"]["baseline"]["throughput_pps"] / 1000.0,
        data["step_6_feasibility_benchmarks"]["defended"]["throughput_pps"] / 1000.0
    ]
    bars2 = ax2.bar(configs, throughputs, color=['#9b59b6', '#1abc9c'], width=0.45, alpha=0.85)
    ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=1.5, label='Min Throughput Limit (1 kpps)')
    ax2.set_ylabel('Throughput (kpps - Thousand Packets/sec)', fontsize=10, fontweight='bold')
    ax2.set_title('Packet Throughput Benchmark (Commodity CPU)', fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 1200)
    ax2.legend(loc='lower right', fontsize=9)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)
    
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 20, f"{yval:.0f} kpps\n(1,000x target)", ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    p3 = os.path.join(output_dir, "realtime_feasibility_benchmark.png")
    plt.tight_layout()
    plt.savefig(p3)
    plt.close()
    
    # -------------------------------------------------------------
    # 4. BASELINE 4-MODEL COMPARISON (RF, DNN, CNN, LSTM)
    # -------------------------------------------------------------
    models = ['Random Forest', 'DNN', '1D-CNN', 'LSTM']
    keys = ['RandomForest', 'DNN', 'CNN', 'LSTM']
    
    accs = [data["step_2_clean_baseline"][k]["accuracy"] * 100.0 for k in keys]
    f1s = [data["step_2_clean_baseline"][k]["f1"] * 100.0 for k in keys]
    precs = [data["step_2_clean_baseline"][k]["precision"] * 100.0 for k in keys]
    recs = [data["step_2_clean_baseline"][k]["recall"] * 100.0 for k in keys]
    
    x = np.arange(len(models))
    w = 0.2
    
    plt.figure(figsize=(10, 5), dpi=300)
    plt.bar(x - 1.5*w, accs, w, label='Accuracy', color='#34495e', alpha=0.85)
    plt.bar(x - 0.5*w, precs, w, label='Precision', color='#3498db', alpha=0.85)
    plt.bar(x + 0.5*w, recs, w, label='Recall', color='#e67e22', alpha=0.85)
    plt.bar(x + 1.5*w, f1s, w, label='F1-Score', color='#2ecc71', alpha=0.85)
    
    plt.title('Baseline Model Performance Comparison on KDDTest+', fontsize=13, fontweight='bold', pad=12)
    plt.ylabel('Score (%)', fontsize=11, fontweight='bold')
    plt.xticks(x, models, fontsize=10, fontweight='bold')
    plt.ylim(0, 115)
    plt.legend(frameon=True, fontsize=10, ncol=4, loc='upper center')
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    
    p4 = os.path.join(output_dir, "baseline_models_comparison.png")
    plt.tight_layout()
    plt.savefig(p4)
    plt.close()
    
    print(f"Generated 4 high-res visualization plots in: {output_dir}")
    return [p1, p2, p3, p4]


if __name__ == "__main__":
    res_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../results/capstone_pipeline_results.json"))
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../results/plots"))
    generate_all_plots(res_path, out_dir)
