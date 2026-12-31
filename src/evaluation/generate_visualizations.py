"""
Visualisation generator for the methodology-v1 results JSON.

Plots (all values read from results/seed_<seed>.json, nothing is invented):
1. Accuracy vs FGSM epsilon: undefended DNN vs the hybrid defense (adaptive attacks).
2. ASR comparison across defense configurations at a fixed attack setting.
3. End-to-end latency (median / p95) against the 50 ms budget.
4. Clean test performance across baseline models.
5. ASR of every attack family (FGSM, PGD, realisable PGD, realisable C&W) across the
   undefended model and every defense configuration.

Usage:
    python src/evaluation/generate_visualizations.py --results results/seed_42.json
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"


def _load(path):
    with open(path) as f:
        return json.load(f)


def _fgsm_curve(block, prefix, eps_list):
    """Accuracy / ASR per epsilon for an {attack_name: metrics} mapping."""
    accs, asrs = [], []
    for eps in eps_list:
        key = prefix + (f"fgsm_eps_{eps}" if prefix else f"fgsm_eps_{eps}")
        m = block[key]
        accs.append(m["accuracy"] * 100.0)
        asrs.append(m["attack_success_rate_percent"])
    return accs, asrs


def plot_accuracy_vs_epsilon(data, out_dir):
    eps_list = [0.01, 0.05, 0.1, 0.2]
    x = [0.0] + eps_list
    clean = data["step_2_clean_baseline"]["DNN"]["test"]["accuracy"] * 100.0

    undef_acc, _ = _fgsm_curve(data["step_3_and_4_baseline_adversarial"], "", eps_list)
    hybrid = data["step_5_defense_evaluation"]["hybrid_at_sanitizer"]
    hyb_acc, _ = _fgsm_curve(hybrid["attacks"], "adaptive_", eps_list)
    transfer_acc, _ = _fgsm_curve(hybrid["attacks"], "transfer_", eps_list)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.plot(x, [clean] + undef_acc, marker="o", linewidth=2.2, color="#d9534f",
            label="Undefended DNN (targeted FGSM)")
    ax.plot(x, [clean] + hyb_acc, marker="s", linewidth=2.2, color="#2e6da4",
            label="Hybrid defense (adaptive FGSM)")
    ax.plot(x, [clean] + transfer_acc, marker="^", linewidth=1.6, linestyle="--", color="#5bc0de",
            label="Hybrid defense (transferred FGSM)")
    ax.set_xlabel(r"Perturbation magnitude ($\epsilon$)", fontsize=11)
    ax.set_ylabel("Accuracy on the adversarial test subset (%)", fontsize=11)
    ax.set_title("Accuracy vs epsilon (targeted attack toward the Normal class)", fontsize=12,
                 fontweight="bold")
    ax.set_ylim(0, 100)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    path = os.path.join(out_dir, "accuracy_vs_epsilon.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_asr_comparison(data, out_dir, attack="adaptive_pgd_eps_0.1"):
    configs = list(data["step_5_defense_evaluation"])
    labels, asrs = ["undefended"], [
        data["step_3_and_4_baseline_adversarial"]["pgd_eps_0.1"]["attack_success_rate_percent"]]
    for cfg in configs:
        m = data["step_5_defense_evaluation"][cfg]["attacks"].get(attack)
        if m is None:
            continue
        labels.append(cfg)
        asrs.append(m["attack_success_rate_percent"])

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
    bars = ax.bar(labels, asrs, color=["#d9534f"] + ["#2e6da4"] * (len(labels) - 1))
    for bar, value in zip(bars, asrs):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.5, f"{value:.1f}%",
                ha="center", fontsize=9)
    ax.set_ylabel("ASR (%) on clean-detected attacks", fontsize=11)
    ax.set_title(f"Adaptive attack success rate ({attack.replace('adaptive_', '')})", fontsize=12,
                 fontweight="bold")
    plt.xticks(rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, max(asrs) * 1.25 + 5)
    fig.tight_layout()
    path = os.path.join(out_dir, "attack_recovery_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_latency(data, out_dir):
    bench = data["step_6_feasibility_benchmarks"]
    names = list(bench)
    medians = [bench[n]["median_latency_ms"] for n in names]
    p95s = [bench[n]["p95_latency_ms"] for n in names]

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    idx = range(len(names))
    ax.bar([i - 0.18 for i in idx], medians, width=0.36, label="median", color="#2e6da4")
    ax.bar([i + 0.18 for i in idx], p95s, width=0.36, label="p95", color="#5bc0de")
    ax.axhline(50.0, color="#d9534f", linestyle="--", label="50 ms budget")
    ax.set_xticks(list(idx))
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=9)
    ax.set_ylabel("Latency per packet (ms, log scale)", fontsize=11)
    ax.set_yscale("log")
    ax.set_title("End-to-end CPU latency: preprocessing → sanitizer → model", fontsize=12,
                 fontweight="bold")
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    path = os.path.join(out_dir, "realtime_feasibility_benchmark.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_baseline_models(data, out_dir):
    clean = data["step_2_clean_baseline"]
    names = list(clean)
    accs = [clean[n]["test"]["accuracy"] * 100 for n in names]
    recalls = [clean[n]["test"]["recall"] * 100 for n in names]
    fprs = [clean[n]["test"]["fpr"] * 100 for n in names]

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=300)
    idx = range(len(names))
    ax.bar([i - 0.25 for i in idx], accs, width=0.25, label="accuracy", color="#2e6da4")
    ax.bar(list(idx), recalls, width=0.25, label="attack recall", color="#5cb85c")
    ax.bar([i + 0.25 for i in idx], fprs, width=0.25, label="FPR", color="#d9534f")
    ax.set_xticks(list(idx))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Percent (%)", fontsize=11)
    ax.set_title("Clean performance on the disjoint KDDTest+ set", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    path = os.path.join(out_dir, "baseline_models_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    return path


ATTACK_FAMILIES = [
    ("fgsm_eps_0.05", "FGSM ε=0.05"),
    ("fgsm_eps_0.2", "FGSM ε=0.20"),
    ("pgd_eps_0.1", "PGD ε=0.10"),
    ("realisable_pgd_eps_0.1", "Realisable PGD ε=0.10"),
    ("cw_l2_inloop_realisable", "C&W (realisable)"),
]


def plot_attack_families(data, out_dir):
    """
    ASR of every attack family across the undefended model and all defenses.

    Undefended attacks are keyed without a prefix; each defense's own adaptive attacks
    carry the `adaptive_` prefix. Missing combinations are skipped, never invented.
    """
    configs = ["undefended"] + list(data["step_5_defense_evaluation"])
    series = {}
    for key, label in ATTACK_FAMILIES:
        values = []
        for cfg in configs:
            if cfg == "undefended":
                m = data["step_3_and_4_baseline_adversarial"].get(key)
            else:
                m = data["step_5_defense_evaluation"][cfg]["attacks"].get("adaptive_" + key)
            values.append(m["attack_success_rate_percent"] if m else None)
        series[label] = values

    fig, ax = plt.subplots(figsize=(11, 5), dpi=300)
    n_cfg = len(configs)
    width = 0.8 / n_cfg
    colors = plt.cm.tab10.colors
    for i, cfg in enumerate(configs):
        vals = [series[label][i] if series[label][i] is not None else 0.0
                for _, label in ATTACK_FAMILIES]
        offsets = [x + (i - (n_cfg - 1) / 2) * width for x in range(len(ATTACK_FAMILIES))]
        ax.bar(offsets, vals, width=width, label=cfg, color=colors[i % len(colors)])

    ax.set_xticks(range(len(ATTACK_FAMILIES)))
    ax.set_xticklabels([label for _, label in ATTACK_FAMILIES], fontsize=9)
    ax.set_ylabel("ASR (%) on clean-detected attacks", fontsize=11)
    ax.set_title("Attack success rate by attack family and defense configuration", fontsize=12,
                 fontweight="bold")
    ax.legend(frameon=True, fontsize=8, ncol=2)
    fig.tight_layout()
    path = os.path.join(out_dir, "attack_family_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_all_plots(results_json_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    data = _load(results_json_path)
    paths = [
        plot_accuracy_vs_epsilon(data, output_dir),
        plot_asr_comparison(data, output_dir),
        plot_latency(data, output_dir),
        plot_baseline_models(data, output_dir),
        plot_attack_families(data, output_dir),
    ]
    for p in paths:
        print(f"wrote {p}")
    return paths


def main(argv=None):
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    parser = argparse.ArgumentParser(description="Generate result plots from a pipeline results JSON")
    parser.add_argument("--results", default=os.path.join(here, "results", "seed_42.json"))
    parser.add_argument("--out", default=os.path.join(here, "results", "plots"))
    args = parser.parse_args(argv)
    generate_all_plots(args.results, args.out)


if __name__ == "__main__":
    main()
