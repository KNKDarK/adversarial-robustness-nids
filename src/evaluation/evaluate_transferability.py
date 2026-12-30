"""
Cross-model transferability reporting.

The transferability numbers are produced by `run_pipeline.py` (attacks crafted
against the undefended DNN, then evaluated on the Random Forest, 1D-CNN and LSTM)
and stored in the results JSON under the `transferability` key. This module only
renders them (matrix printout + heatmap); it never invents values.

Usage:
    python src/evaluation/evaluate_transferability.py \
        --results results/seed_42.json --out results/plots
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_transferability(results_json_path: str) -> dict:
    with open(results_json_path) as f:
        data = json.load(f)
    if "transferability" not in data:
        raise KeyError("results JSON has no 'transferability' section; rerun run_pipeline.py")
    return data["transferability"]


def print_matrix(transfer: dict) -> None:
    targets = list(transfer)
    attacks = list(transfer[targets[0]]["attacks"])
    print("=" * 78)
    print("Cross-model transferability (attacks crafted on the undefended DNN)")
    print("=" * 78)
    header = f"{'attack':<20}" + "".join(f"{t:>14}" for t in targets)
    print(header)
    for attack in attacks:
        row = f"{attack:<20}"
        for target in targets:
            row += f"{transfer[target]['attacks'][attack]['accuracy'] * 100:13.2f}%"
        print(row)
    print(f"{'clean':<20}" + "".join(f"{transfer[t]['clean_accuracy'] * 100:13.2f}%" for t in targets))


def plot_heatmap(transfer: dict, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    targets = list(transfer)
    attacks = list(transfer[targets[0]]["attacks"])

    matrix = np.array([[transfer[t]["attacks"][a]["accuracy"] * 100 for t in targets]
                       for a in attacks])
    clean = np.array([transfer[t]["clean_accuracy"] * 100 for t in targets])

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels([f"{t}\n(clean {c:.1f}%)" for t, c in zip(targets, clean)], fontsize=9)
    ax.set_yticks(range(len(attacks)))
    ax.set_yticklabels(attacks, fontsize=9)
    for i in range(len(attacks)):
        for j in range(len(targets)):
            ax.text(j, i, f"{matrix[i, j]:.1f}%", ha="center", va="center", fontsize=8)
    ax.set_title("Transferability of targeted attacks crafted on the undefended DNN",
                 fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Target accuracy (%)")
    fig.tight_layout()

    path = os.path.join(output_dir, "transferability_heatmap.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv=None):
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    parser = argparse.ArgumentParser(description="Render the transferability matrix from pipeline results")
    parser.add_argument("--results", default=os.path.join(here, "results", "seed_42.json"))
    parser.add_argument("--out", default=os.path.join(here, "results", "plots"))
    args = parser.parse_args(argv)

    transfer = load_transferability(args.results)
    print_matrix(transfer)
    path = plot_heatmap(transfer, args.out)
    print(f"Heatmap written to {path}")


if __name__ == "__main__":
    main()
