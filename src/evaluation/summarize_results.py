"""
Aggregate multi-seed pipeline runs into results/summary.json (mean +/- std) and
regenerate the derived result tables (Markdown + LaTeX) used by the README.

Only values present in results/seed_<seed>.json are aggregated; nothing is
computed that did not come from an actual pipeline run.
"""

import datetime
import glob
import json
import os

import numpy as np

METRIC_KEYS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "asr",
    "attack_success_rate_percent",
    "n_eligible",
    "n_flipped",
    "clean_recall",
    "robust_recall",
    "fpr_clean",
    "fpr_adv",
    "fnr",
    "evasion_rate_percent",
]


BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 0


def _bootstrap_ci(values, n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED):
    """
    95% percentile bootstrap CI of the mean over the available runs.

    With n = 6 seeds this is a coarse interval and is reported as such; it is
    deterministic (fixed RNG seed) so summary.json is reproducible.
    """
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _stat(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    lo, hi = _bootstrap_ci(values)
    stat = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "n": len(values),
    }
    if lo is not None:
        stat["ci95_low"] = lo
        stat["ci95_high"] = hi
    return stat


def _aggregate_metrics(runs_metrics):
    """runs_metrics: list of metric dicts (one per seed)."""
    agg = {}
    for key in METRIC_KEYS:
        values = [m.get(key) for m in runs_metrics]
        if all(v is None for v in values):
            continue
        agg[key] = _stat(values)
    return agg


def _load_runs(results_dir):
    runs = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "seed_*.json"))):
        if path.endswith("_fast.json"):
            continue  # smoke runs are never aggregated
        with open(path) as f:
            data = json.load(f)
        seed = int(data.get("meta", {}).get("seed", os.path.basename(path)[5:-5]))
        runs[seed] = data
    if not runs:
        raise FileNotFoundError(f"No results/seed_*.json files found in {results_dir}")
    return dict(sorted(runs.items()))


def summarize(results_dir: str) -> dict:
    runs = _load_runs(results_dir)
    seeds = list(runs.keys())

    summary = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "seeds": seeds,
        "n_runs": len(seeds),
        "protocol_version": runs[seeds[0]]["meta"].get("protocol_version"),
        "clean": {},
        "undefended_attacks": {},
        "defense_attacks": {},
        "random_noise_control": {},
        "latency": {},
    }

    # Clean baseline: validation split + test, per model
    models = list(runs[seeds[0]]["step_2_clean_baseline"].keys())
    for model in models:
        summary["clean"][model] = {
            split: _aggregate_metrics([r["step_2_clean_baseline"][model][split] for r in runs.values()])
            for split in ("validation_split", "test")
        }

    # Undefended robustness
    attack_names = list(runs[seeds[0]]["step_3_and_4_baseline_adversarial"].keys())
    for attack in attack_names:
        summary["undefended_attacks"][attack] = _aggregate_metrics(
            [r["step_3_and_4_baseline_adversarial"][attack] for r in runs.values()]
        )

    # Defense evaluation (adaptive + transferred)
    for config in runs[seeds[0]]["step_5_defense_evaluation"]:
        summary["defense_attacks"][config] = {"clean": _aggregate_metrics(
            [r["step_5_defense_evaluation"][config]["clean"] for r in runs.values()])}
        attacks = runs[seeds[0]]["step_5_defense_evaluation"][config]["attacks"].keys()
        summary["defense_attacks"][config]["attacks"] = {
            attack: _aggregate_metrics(
                [r["step_5_defense_evaluation"][config]["attacks"][attack] for r in runs.values()])
            for attack in attacks
        }

    # Random-noise control
    for scope in runs[seeds[0]].get("random_noise_control", {}):
        summary["random_noise_control"][scope] = {
            name: _aggregate_metrics([r["random_noise_control"][scope][name] for r in runs.values()])
            for name in runs[seeds[0]]["random_noise_control"][scope]
        }

    # Latency (mean/std of the median/p95/throughput reported by each run)
    latency_keys = ["median_latency_ms", "p95_latency_ms", "mean_latency_ms",
                    "throughput_samples_per_sec"]
    for config in runs[seeds[0]]["step_6_feasibility_benchmarks"]:
        summary["latency"][config] = {
            key: _stat([r["step_6_feasibility_benchmarks"][config][key] for r in runs.values()])
            for key in latency_keys
        }

    summary_path = os.path.join(results_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    _write_markdown(summary, os.path.join(results_dir, "summary_tables.md"))
    _write_latex(summary, os.path.join(results_dir, "latex_tables.tex"))
    return summary


def _fmt(stat, scale=100.0, digits=2, ci=False):
    if stat is None:
        return "n/a"
    k = 1.0 if scale == 1.0 else scale
    text = f"{stat['mean'] * k:.{digits}f} ± {stat['std'] * k:.{digits}f}"
    if ci and "ci95_low" in stat:
        text += f" [{stat['ci95_low'] * k:.{digits}f}, {stat['ci95_high'] * k:.{digits}f}]"
    return text


def _write_markdown(summary: dict, path: str):
    seeds = ", ".join(str(s) for s in summary["seeds"])
    lines = [
        "# Result tables (generated by `src/evaluation/summarize_results.py`)",
        "",
        f"Seeds: {seeds} (mean ± std over {summary['n_runs']} run(s)). "
        f"Protocol: `{summary['protocol_version']}`.",
        "All values are percentages except where noted; every number is traceable to "
        "`results/seed_<seed>.json` via `results/summary.json`.",
        "",
        "## Clean performance (held-out test set)",
        "",
        "Values are `mean ± std [95% bootstrap CI of the mean]`; the CI is coarse at n = 6 seeds.",
        "",
        "| Model | Validation-split accuracy | Test accuracy | Test recall (attack TPR) | Test FPR | Test F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for model, splits in summary["clean"].items():
        val, test = splits["validation_split"], splits["test"]
        lines.append(
            f"| {model} | {_fmt(val['accuracy'], ci=True)}% | {_fmt(test['accuracy'], ci=True)}% | "
            f"{_fmt(test['recall'], ci=True)}% | {_fmt(test['fpr'], ci=True)}% | "
            f"{_fmt(test['f1'], digits=4)} |"
        )

    lines += [
        "",
        "## Undefended DNN under targeted attacks (adversarial test subset)",
        "",
        "ASR = conditional evasion rate on samples detected on clean input; "
        "FNR = legacy unconditional evasion rate.",
        "",
        "| Attack | Accuracy | ASR | FNR (legacy) | n flipped / eligible |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, m in summary["undefended_attacks"].items():
        nf = m.get("n_flipped", {})
        ne = m.get("n_eligible", {})
        pair = f"{nf['mean']:.0f} / {ne['mean']:.0f}" if nf and ne else "n/a"
        lines.append(
            f"| {name} | {_fmt(m['accuracy'])}% | "
            f"{_fmt(m['attack_success_rate_percent'], scale=1.0, ci=True)}% | "
            f"{_fmt(m['fnr'])}% | {pair} |"
        )

    lines += [
        "",
        "## Defense configurations (adaptive attacks vs transferred attacks)",
        "",
        "`adaptive_*` attacks were generated against that exact configuration "
        "(`attack_source = adaptive_on_defense`, BPDA through the sanitizer). "
        "`transfer_*` attacks were generated against the undefended DNN "
        "(`attack_source = undefended`).",
        "",
        "| Config | Attack | Accuracy | ASR (adaptive) | FNR |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for config, block in summary["defense_attacks"].items():
        for name, m in block["attacks"].items():
            if not name.startswith("adaptive_"):
                continue
            lines.append(
                f"| {config} | {name.replace('adaptive_', '')} | {_fmt(m['accuracy'])}% | "
                f"{_fmt(m['attack_success_rate_percent'], scale=1.0)}% | {_fmt(m['fnr'])}% |"
            )
        for name, m in block["attacks"].items():
            if not name.startswith("transfer_"):
                continue
            lines.append(
                f"| {config} | {name.replace('transfer_', '')} (transfer) | {_fmt(m['accuracy'])}% | "
                f"{_fmt(m['attack_success_rate_percent'], scale=1.0)}% | {_fmt(m['fnr'])}% |"
            )

    lines += [
        "",
        "## Gaussian random-noise control (not an attack)",
        "",
        "| Scope | Noise level | Accuracy | ASR |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for scope, block in summary["random_noise_control"].items():
        for name, m in block.items():
            lines.append(
                f"| {scope} | sigma = {name.replace('random_noise_sigma_', '')} | "
                f"{_fmt(m['accuracy'])}% | {_fmt(m['attack_success_rate_percent'], scale=1.0)}% |"
            )

    lines += [
        "",
        "## End-to-end latency (preprocessing → sanitizer → model, single packet)",
        "",
        "| Configuration | Median latency | p95 latency | Throughput |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for config, m in summary["latency"].items():
        lines.append(
            f"| {config} | {m['median_latency_ms']['mean']:.4f} ms | {m['p95_latency_ms']['mean']:.4f} ms | "
            f"{m['throughput_samples_per_sec']['mean']:.0f} samples/s |"
        )

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _latex_escape(text: str) -> str:
    return text.replace("_", r"\_")


def _write_latex(summary: dict, path: str):
    lines = [
        "% Auto-generated by src/evaluation/summarize_results.py -- do not edit by hand.",
        "% Mean +- std over seeds: " + ", ".join(str(s) for s in summary["seeds"]),
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Clean performance on NSL-KDD (mean $\pm$ std over seeds).}",
        r"\begin{tabular}{lccc}",
        r"\hline",
        r"Model & Val accuracy & Test accuracy & Test FPR \\",
        r"\hline",
    ]
    for model, splits in summary["clean"].items():
        val, test = splits["validation_split"], splits["test"]
        lines.append(
            f"{model} & {_fmt(val['accuracy'])}\\% & {_fmt(test['accuracy'])}\\% & "
            f"{_fmt(test['fpr'])}\\% \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    lines += [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Targeted attacks against the undefended DNN (mean $\pm$ std over seeds).}",
        r"\begin{tabular}{lccc}",
        r"\hline",
        r"Attack & Accuracy & ASR & FNR (legacy) \\",
        r"\hline",
    ]
    for name, m in summary["undefended_attacks"].items():
        lines.append(
            f"{_latex_escape(name)} & {_fmt(m['accuracy'])}\\% & "
            f"{_fmt(m['attack_success_rate_percent'], scale=1.0)}\\% & {_fmt(m['fnr'])}\\% \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    lines += [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Adaptive attacks against each defense configuration (mean $\pm$ std over seeds).}",
        r"\begin{tabular}{llccc}",
        r"\hline",
        r"Config & Attack & Accuracy & ASR & FNR \\",
        r"\hline",
    ]
    for config, block in summary["defense_attacks"].items():
        for name, m in block["attacks"].items():
            if not name.startswith("adaptive_"):
                continue
            lines.append(
                f"{_latex_escape(config)} & {_latex_escape(name.replace('adaptive_', ''))} & "
                f"{_fmt(m['accuracy'])}\\% & {_fmt(m['attack_success_rate_percent'], scale=1.0)}\\% & "
                f"{_fmt(m['fnr'])}\\% \\\\"
            )
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table}", ""]

    # LaTeX needs \pm instead of the Unicode sign
    body = "\n".join(lines).replace("±", r"$\pm$")
    with open(path, "w") as f:
        f.write(body + "\n")


if __name__ == "__main__":
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../results"))
    s = summarize(here)
    print(f"Summarised seeds {s['seeds']} -> {here}/summary.json")
