"""
Tests for the seed aggregation layer (`src/evaluation/summarize_results.py`).

The aggregator is what every reported mean ± std comes from, so it is tested
directly: statistics, bootstrap confidence intervals, the handling of missing
values, and the generated Markdown/LaTeX tables.
"""

import json
import os

import pytest

from src.evaluation.summarize_results import (
    BOOTSTRAP_RESAMPLES,
    _aggregate_metrics,
    _fmt,
    _stat,
    _write_latex,
    _write_markdown,
)


def test_stat_matches_numpy():
    values = [0.2, 0.4, 0.6, 0.8, 1.0]
    stat = _stat(values)
    assert stat["n"] == len(values)
    assert stat["mean"] == pytest.approx(0.6)
    assert stat["std"] == pytest.approx(0.31622776601683794)
    assert stat["min"] == pytest.approx(0.2)
    assert stat["max"] == pytest.approx(1.0)


def test_stat_ignores_missing_values():
    stat = _stat([0.5, None, 0.7, None])
    assert stat["n"] == 2
    assert stat["mean"] == pytest.approx(0.6)


def test_stat_returns_none_when_everything_is_missing():
    assert _stat([None, None]) is None


def test_bootstrap_uses_the_documented_number_of_resamples():
    assert BOOTSTRAP_RESAMPLES >= 1000


def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    values = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]
    first = _stat(values)
    second = _stat(values)
    assert first["ci95_low"] == second["ci95_low"]
    assert first["ci95_high"] == second["ci95_high"]
    assert first["ci95_low"] <= first["mean"] <= first["ci95_high"]


def test_bootstrap_ci_is_not_degenerate_for_identical_values():
    stat = _stat([0.25] * 6)
    assert stat["ci95_low"] == pytest.approx(0.25)
    assert stat["ci95_high"] == pytest.approx(0.25)


def test_ci_narrows_with_more_spread_free_samples():
    narrow = _stat([0.30, 0.31, 0.29, 0.30, 0.305, 0.295])
    wide = _stat([0.05, 0.55, 0.10, 0.50, 0.20, 0.40])
    assert (narrow["ci95_high"] - narrow["ci95_low"]) < (wide["ci95_high"] - wide["ci95_low"])


def test_single_run_has_no_ci():
    stat = _stat([0.42])
    assert stat["n"] == 1
    assert "ci95_low" not in stat


def test_aggregate_metrics_skips_all_missing_keys():
    runs = [{"accuracy": 0.8, "precision": None}, {"accuracy": 0.9, "precision": None}]
    agg = _aggregate_metrics(runs)
    assert "accuracy" in agg
    assert "precision" not in agg
    assert agg["accuracy"]["n"] == 2


def test_fmt_scales_and_optional_ci():
    stat = _stat([0.10, 0.20, 0.30])
    assert _fmt(stat, scale=1.0).startswith("0.20 ± ")
    assert _fmt(stat, scale=1.0, ci=True).endswith("]")
    assert _fmt(None) == "n/a"


def _synthetic_summary():
    stat = _stat([0.5, 0.6, 0.7])
    return {
        "seeds": [1, 2, 3],
        "n_runs": 3,
        "protocol_version": "test",
        "clean": {"DNN": {"validation_split": {"accuracy": stat},
                          "test": {"accuracy": stat, "recall": stat, "fpr": stat, "f1": stat}}},
        "undefended_attacks": {"fgsm_eps_0.05": {**stat, "accuracy": stat,
                                                 "attack_success_rate_percent": stat,
                                                 "fnr": stat, "n_flipped": stat, "n_eligible": stat}},
        "defense_attacks": {"hybrid": {"clean": {"accuracy": stat}, "attacks": {
            "adaptive_fgsm_eps_0.05": {**stat, "accuracy": stat, "attack_success_rate_percent": stat, "fnr": stat},
            "transfer_fgsm_eps_0.05": {**stat, "accuracy": stat, "attack_success_rate_percent": stat, "fnr": stat},
        }}},
        "random_noise_control": {"undefended": {"random_noise_sigma_0.05": {
            **stat, "accuracy": stat, "attack_success_rate_percent": stat}}},
        "latency": {"baseline": {"median_latency_ms": stat, "p95_latency_ms": stat,
                                 "mean_latency_ms": stat, "throughput_samples_per_sec": stat}},
    }


def test_markdown_and_latex_tables_are_written(tmp_path):
    summary = _synthetic_summary()
    md = tmp_path / "tables.md"
    tex = tmp_path / "tables.tex"
    _write_markdown(summary, str(md))
    _write_latex(summary, str(tex))

    text = md.read_text()
    for heading in ("## Clean performance", "## Undefended DNN", "## Defense configurations",
                    "## Gaussian random-noise control", "## End-to-end latency"):
        assert heading in text
    assert "95% bootstrap CI" in text
    # adaptive and transferred rows both rendered
    assert "(transfer)" in text

    latex = tex.read_text()
    assert "\\begin{table}" in latex
    assert "$\\pm$" in latex


def test_committed_results_satisfy_the_documented_schema():
    """Contract test on a committed results file (skipped when it is absent)."""
    path = os.path.join("results", "seed_42.json")
    if not os.path.exists(path):
        pytest.skip("results/seed_42.json not present")
    with open(path) as f:
        data = json.load(f)

    required_top = {"meta", "evaluation_subset", "step_2_clean_baseline",
                    "step_3_and_4_baseline_adversarial", "step_5_defense_evaluation",
                    "random_noise_control", "step_6_feasibility_benchmarks"}
    assert required_top.issubset(data.keys())

    subset = data["evaluation_subset"]
    assert subset["size"] == len(subset["indices"]) == 2500

    required_attack = {"attack_success_rate_percent", "n_eligible", "n_flipped",
                       "clean_recall", "robust_recall", "fpr_clean", "fpr_adv",
                       "attack_targeted", "target_class", "attack_source"}
    for name, metrics in data["step_3_and_4_baseline_adversarial"].items():
        missing = required_attack - set(metrics)
        assert not missing, f"{name} missing {missing}"
        assert metrics["attack_targeted"] is True
        assert metrics["target_class"] == 0

    realisable = [n for n in data["step_3_and_4_baseline_adversarial"] if "realisable" in n]
    assert realisable, "no packet-realisable attack in the results"
    for name in realisable:
        assert data["step_3_and_4_baseline_adversarial"][name]["integer_field_violations"] == 0

    for config, block in data["step_5_defense_evaluation"].items():
        assert block["attack_source"] == "adaptive_on_defense"
        assert any(a.startswith("adaptive_") for a in block["attacks"]), config
        assert any(a.startswith("transfer_") for a in block["attacks"]), config
