# Adversarial Robustness of Deep Learning Models in Network Intrusion Detection Systems (NIDS)

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1-orange.svg)](https://pytorch.org/)
[![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-green.svg)](https://scikit-learn.org/)
[![IBM ART 1.20.1](https://img.shields.io/badge/IBM_ART-1.20.1-red.svg)](https://github.com/Trusted-AI/adversarial-robustness-toolbox)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![tests](https://github.com/KNKDarK/adversarial-robustness-nids/actions/workflows/tests.yml/badge.svg)](https://github.com/KNKDarK/adversarial-robustness-nids/actions/workflows/tests.yml)

This repository evaluates how easily a binary network intrusion detector trained on NSL-KDD can be
evaded by gradient-based, traffic-constrained perturbations, and measures how much a set of defenses
(adversarial training, input quantisation, temperature scaling, distillation) actually recovers when
the attacker is **adaptive**. It reports the corrected conditional attack-success metric (alongside the
older unconditional evasion metric) and is explicit about which defenses only produce gradient masking.

Every number in this README comes from `results/seed_{42,43,44,45,46,47}.json` (aggregated by
`src/evaluation/summarize_results.py` into `results/summary.json` and `results/summary_tables.md`).
Nothing is hand-edited; the pipeline is the only writer of result files. The pre-fix baseline
(`results/legacy_pre_fix_results.json`) is kept only for the before/after comparison in
`IMPROVEMENT_REPORT.md`; `results/capstone_pipeline_results.json` is a backwards-compatibility mirror of
the most recent run and is not a source of reported numbers.

---

## Scope & limitations (read before citing any number)

- **Feature-space evaluation, with packet-level type constraints.** Attacks perturb the 122-dimensional
  preprocessed feature vector. The 90 immutable protocol/service/flag features are held fixed, and the
  `realisable_pgd_*` / `*_cw_l2_inloop_realisable` variants additionally enforce *packet realisability*:
  integer count fields are rounded to integers, rate/ratio fields are clipped to `[0, 1]`, one-hot blocks
  keep their binary form, and everything stays in the fitted feature domain. No attack is converted back
  into bytes on the wire, so wire-level feasibility is argued, not demonstrated.
- **NSL-KDD is dated.** It is a 2009 re-release of KDD'99 with known duplicate/age issues. Test-set
  accuracy around 78–80% reflects concept drift and unseen attack classes, not model weakness.
- **Single-binary task.** Only Normal vs Attack is attacked. The 5-class macro labels are preprocessed
  but not used by the pipeline.
- **No defense in this repository survives a strong adaptive attacker.** Under an L∞-bounded threat model
  the hybrid lowers ASR by ~1.2–1.45×; under a minimum-distance C&W attacker every defense is evaded at
  89–95% (packet-realisable) and 93–100% (unconstrained). See
  [Failure Analysis](#failure-analysis-what-does-not-work-and-why).
- **Latency is measured on a 2-vCPU cloud sandbox** (~0.11 ms/packet on the vectorised preprocessing path)
  and is machine-dependent, not line-rate hardware evidence.

---

## Quickstart (exact tested commands)

Python 3.11, CPU only. The dataset is **not** committed (`data/` is gitignored); fetch NSL-KDD once:

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Dataset (KDDTrain+.txt / KDDTest+.txt from any NSL-KDD mirror)
mkdir -p data/raw/nsl_kdd
# place KDDTrain+.txt and KDDTest+.txt in data/raw/nsl_kdd/

# 3. Full pipeline, six seeds + summary  (~8-9 min per seed on 2 CPU cores)
python run_pipeline.py --seeds 42 43 44 45 46 47 --summarize

#    ...or the same via the Makefile (`make help` lists every target)
make venv data      # create .venv, install pins, download NSL-KDD
make seeds plots    # six-seed matrix + summary, then regenerate plots/tables

# 4. Plots and tables
python src/evaluation/generate_visualizations.py --results results/seed_42.json
python src/evaluation/evaluate_transferability.py --results results/seed_42.json
python src/evaluation/summarize_results.py

# 5. Tests
pytest
```

Smoke test without producing reportable numbers (reduced epochs/subsets): `python run_pipeline.py --seed 42 --fast`.
Fast runs write `results/seed_<seed>_fast.json` and are excluded from `summary.json`, so a smoke test can
never overwrite the reported results.

---

## Methodology

### Data split (leakage-free)

`KDDTrain+` (125,973 rows) is stratified-split **before any transformer is fitted**:

| Split | Rows | Purpose |
| :--- | ---: | :--- |
| train | 107,077 | fit `OneHotEncoder` + `MinMaxScaler`, train all models |
| validation | 18,896 | fit temperature scaling, report clean parity |
| test (`KDDTest+`) | 22,544 | disjoint evaluation (also the source of the attack subset) |

The categorical vocabulary (3 protocol + 70 service + 11 flag values) is a fixed schema, declared in
`src/preprocessing/nsl_kdd.py`, so the feature space is always 122-dimensional and independent of the
split. Scaled values are clipped to `[0, 1]` because validation/test rows can exceed the train range.
The adversarial evaluation subset is a **seeded** random sample of `KDDTest+` (`n = 2500`, ~57% malicious);
its exact indices are stored under `evaluation_subset.indices` in each results JSON.

### Targeted attacks with in-loop constraints and realisability

All attacks are **targeted**: they minimise the loss of the *Normal* class (label 0), i.e. they try to
make malicious traffic look benign (`attack_targeted: true`, `target_class: 0`).

| Attack key | What it is |
| :--- | :--- |
| `fgsm_eps_*` | targeted FGSM, L∞ ε ∈ {0.01, 0.05, 0.10, 0.20} |
| `pgd_eps_*` | targeted PGD, 10 steps, ε ∈ {0.05, 0.10}, seeded random start |
| `realisable_pgd_eps_*` | same PGD, but every step ends in the packet-realisability projection (integers, rates, one-hot) |
| `eot_pgd_eps_0.1` | PGD averaged over 5 quantiser-dither draws (expectation-over-transformation) |
| `cw_l2_inloop` | targeted C&W L2, 100 Adam steps in tanh space, constraints applied *inside* the loop |
| `cw_l2_inloop_realisable` | same, plus the realisability projection inside the loop |
| `cw_l2_art` | IBM ART C&W (10 binary-search steps) with the mask applied **post-hoc** — kept for comparison only |
| `random_noise_sigma_*` | Gaussian control at the same sigma |

Every PGD iteration projects onto the valid traffic set **inside the loop**: clip to `[0, 1]`, project
into the L∞ ball around the clean input, restore the 90 immutable features bitwise, and (for the
realisable variants) round count fields and clip rate fields. `RealisabilityProjection`
(`src/preprocessing/nsl_kdd.py`) maintains 17 mutable integer fields and 15 mutable rate fields for the
current schema and reports `integer_field_violations` per attack (0 for every realisable attack in all
six seeds). `RealisabilityProjection.decode_numeric` inverts the scaler to raw KDD field values, so the
claim is checkable field by field (`tests/test_realisability.py`); it is still a feature-level bridge, not
a PCAP writer.

### ASR definition (corrected)

- **Eligible set** = attack samples (`y_true == 1`) that the model detects as Attack on the **clean** input.
- **ASR** = fraction of the eligible set labelled Normal on the **adversarial** input
  (`asr`, `attack_success_rate_percent`, `n_eligible`, `n_flipped`).
- The old unconditional metric (fraction of *all* attack samples labelled Normal) is still reported as
  `fnr` / `evasion_rate_percent`. It is **not** ASR: it counts samples the detector already missed.
- `clean_recall`, `robust_recall`, `fpr_clean`, `fpr_adv` are stored with every attack so the conditional
  definition is auditable.

### Defense configurations

| Config | What it is |
| :--- | :--- |
| `adversarial_training` | DNN retrained on 12k clean + FGSM (ε=0.01, 0.05) + PGD (ε=0.10) examples generated from the **train** split |
| `input_sanitizer` | baseline DNN + quantisation of mutable features to a 0.05 grid |
| `temperature_scaled` | baseline DNN with temperature fitted on the validation split (calibration only) |
| `distilled_student` | true teacher→student soft-label distillation (`src/defenses/distillation.py`) |
| `hybrid_at_sanitizer` | adversarial training on **sanitised** clean+adversarial data, sanitised at test time, temperature-scaled |

Each configuration is attacked twice: with **fresh adaptive** white-box attacks generated against that
exact configuration (`attack_source: "adaptive_on_defense"`, with a straight-through estimator/BPDA
through the quantiser, plus an EOT variant), and with the attacks generated against the **undefended**
DNN (`attack_source: "undefended"`, prefixed `transfer_`). The gap between the two is the size of the
gradient-masking illusion. Clean and adversarial training halves are sanitised identically.

---

## Results (mean ± std over seeds 42–47)

Reproduced verbatim in [`results/summary_tables.md`](./results/summary_tables.md); full JSON in
[`results/summary.json`](./results/summary.json). Per-seed files: `results/seed_{42..47}.json`.

**Statistical reporting.** Every table shows `mean ± std` over the six seeds. `results/summary.json` (and the
aggregated tables) additionally store a 95 % percentile **bootstrap CI of the mean** (`ci95_low`,
`ci95_high`, 10,000 resamples, fixed RNG seed) for every metric. At n = 6 the interval is coarse and is
reported as such rather than as a confidence claim; the C&W attacks use a 600-sample subset (≈231 eligible)
so their interval stays informative.

### Clean performance

| Model | Validation accuracy | Test accuracy | Test attack recall | Test FPR |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest | 99.78 ± 0.02% | 77.80 ± 1.05% | 63.06 ± 1.82% | 2.72 ± 0.04% |
| DNN | 99.45 ± 0.06% | 79.23 ± 1.31% | 67.79 ± 1.71% | 5.64 ± 1.81% |
| 1D-CNN | 98.58 ± 0.31% | 73.13 ± 1.50% | 58.48 ± 3.09% | 7.52 ± 0.65% |
| LSTM | 92.78 ± 4.28% | 76.74 ± 6.12% | 64.08 ± 13.34% | 6.53 ± 4.52% |

The LSTM remains the least stable baseline (see [Failure Analysis §4](#4-the-lstm-is-still-seed-sensitive)).

### Undefended DNN under targeted attacks (n = 2500 test subset, ~946 eligible)

| Attack | Accuracy | ASR (conditional) | FNR (legacy) | Integer-field violations |
| :--- | :---: | :---: | :---: | :---: |
| FGSM ε=0.01 | 78.17 ± 1.63% | 3.53 ± 0.87% | 34.91 ± 2.02% | ~15,200 |
| FGSM ε=0.05 | 76.51 ± 1.62% | 9.18 ± 1.87% | 38.73 ± 1.47% | ~14,100 |
| FGSM ε=0.10 | 74.97 ± 1.38% | 14.44 ± 2.19% | 42.29 ± 1.37% | ~13,700 |
| FGSM ε=0.20 | 71.38 ± 1.51% | 25.88 ± 2.75% | 49.97 ± 2.51% | ~10,700 |
| PGD ε=0.05 (10 steps) | 76.33 ± 1.57% | 9.65 ± 1.73% | 39.06 ± 1.41% | ~14,600 |
| PGD ε=0.10 (10 steps) | 74.35 ± 1.48% | 16.21 ± 1.80% | 43.46 ± 2.01% | ~14,000 |
| **Realisable** PGD ε=0.05 | 76.50 ± 1.61% | 9.16 ± 1.78% | 38.72 ± 1.44% | **0** |
| **Realisable** PGD ε=0.10 | 74.53 ± 1.56% | 15.40 ± 1.56% | 42.92 ± 1.91% | **0** |
| C&W L2, in-loop (600-sample subset, ~231 eligible) | 43.06 ± 2.12% | **99.75 ± 0.60%** | 99.85 ± 0.37% | ~920 |
| C&W L2, in-loop **+ realisable** | 44.89 ± 2.57% | **94.62 ± 2.85%** | 96.32 ± 2.06% | **0** |
| C&W L2, ART (post-hoc projection, legacy) | 53.83 ± 3.17% | 71.03 ± 8.66% | 80.48 ± 5.78% | ~385 |
| Gaussian noise, σ=0.05 (**control**) | 74.40 ± 1.34% | 1.37 ± 0.46% | — | — |
| Gaussian noise, σ=0.10 (**control**) | 70.87 ± 1.58% | 1.68 ± 0.44% | — | — |

"Integer-field violations" counts, over the whole evaluated subset (2,500 rows × 17 mutable integer
fields for the ε-attacks, 600 × 17 for the C&W attacks), how many entries are not integers in raw units
(`integer_field_violations` in the results JSON; the values above are the seed-42 counts). Only the
realisable variants are guaranteed to be 0 by construction.

Two observations:

1. **Gradient attacks are not generic noise.** At matching magnitude FGSM flips 6.7–8.6× more
   clean-detected attacks than Gaussian noise (ε=0.05: 9.18% vs 1.37%; ε=0.10: 14.44% vs 1.68%).
2. **Realisability costs little.** Rounding count fields and clipping rates removes only ~0.8
   percentage points of ASR for PGD (16.21% → 15.40% at ε=0.10) and ~5.1 points for C&W
   (99.75% → 94.62%). The attack survives packet-level type constraints; the earlier in-loop C&W of
   this project (30 iterations, ε=0.1 cap) reached only 0.00–22% ASR and was badly under-optimised —
   with 100 Adam steps at lr=0.1 in tanh space it evades essentially every eligible sample (99.75%,
   0.60 std).
   ART's C&W is ~29 points weaker than the in-loop implementation on the same subset, because ART applies
   the immutability mask only after optimisation and never enforces realisability (≈385 integer-field
   violations remain, versus 0 for the realisable variant).

### Defense configurations under adaptive vs transferred attacks

| Config | Attack | Adaptive ASR | Transferred ASR | Adaptive accuracy |
| :--- | :--- | :---: | :---: | :---: |
| none (undefended) | FGSM ε=0.05 | 9.18 ± 1.87% | — | 76.51 ± 1.62% |
| none (undefended) | FGSM ε=0.20 | 25.88 ± 2.75% | — | 71.38 ± 1.51% |
| none (undefended) | PGD ε=0.10 | 16.21 ± 1.80% | — | 74.35 ± 1.48% |
| none (undefended) | C&W (in-loop, realisable) | 94.62 ± 2.85% | — | 44.89 ± 2.57% |
| adversarial training | FGSM ε=0.05 | 8.13 ± 1.86% | 2.96 ± 1.16% | 77.51 ± 0.45% |
| adversarial training | FGSM ε=0.20 | 17.66 ± 2.64% | 5.27 ± 1.81% | 74.30 ± 0.95% |
| adversarial training | PGD ε=0.10 | 12.43 ± 1.94% | 4.79 ± 1.13% | 75.94 ± 0.62% |
| adversarial training | C&W (in-loop, realisable) | **92.75 ± 3.52%** | — | 45.69 ± 1.39% |
| input sanitizer | FGSM ε=0.05 | 9.44 ± 1.96% | 9.56 ± 1.87% | 76.52 ± 1.60% |
| input sanitizer | PGD ε=0.10 | 16.55 ± 1.79% | 16.48 ± 1.84% | 74.35 ± 1.49% |
| input sanitizer | EOT-PGD ε=0.10 | 16.23 ± 1.83% | — | 74.43 ± 1.49% |
| input sanitizer | C&W (in-loop, realisable) | 94.40 ± 3.13% | — | 44.97 ± 2.68% |
| temperature scaling | PGD ε=0.10 | 16.21 ± 1.80% | 16.21 ± 1.80% | 74.35 ± 1.48% |
| temperature scaling | C&W (in-loop, realisable) | 94.62 ± 2.85% | — | 44.89 ± 2.57% |
| distilled student | PGD ε=0.10 | 15.55 ± 2.66% | 14.34 ± 2.47% | 73.53 ± 1.63% |
| distilled student | C&W (in-loop, realisable) | 89.42 ± 5.52% | — | 46.97 ± 2.59% |
| **hybrid (AT + sanitizer + T)** | FGSM ε=0.05 | **7.48 ± 1.97%** | 3.45 ± 1.53% | 77.79 ± 1.29% |
| **hybrid (AT + sanitizer + T)** | FGSM ε=0.20 | **17.80 ± 2.73%** | 6.47 ± 3.16% | 74.51 ± 1.33% |
| **hybrid (AT + sanitizer + T)** | PGD ε=0.10 | **12.85 ± 2.88%** | 5.25 ± 1.11% | 75.95 ± 1.38% |
| **hybrid (AT + sanitizer + T)** | EOT-PGD ε=0.10 | **12.75 ± 2.89%** | — | 75.99 ± 1.40% |
| **hybrid (AT + sanitizer + T)** | C&W (in-loop, realisable) | **94.31 ± 3.83%** | — | 45.08 ± 2.69% |

Clean accuracy on the same subset: temperature scaling 79.29 ± 1.60%, input sanitizer 79.40 ± 1.52%,
adversarial training 79.81 ± 0.52%, distilled student 80.14 ± 0.49%, hybrid 80.45 ± 1.43%
(undefended 79.23 ± 1.31%).

![Attack success rate by attack family and defense configuration](results/plots/attack_family_comparison.png)

Reading:

- Only adversarial training (alone or inside the hybrid) reduces adaptive ASR, and only by ~1.2–1.45×
  under an L∞-bounded attacker (FGSM ε=0.10: 14.44% → 11.92%; FGSM ε=0.20: 25.88% → 17.80%;
  PGD ε=0.10: 16.21% → 12.85%).
- Quantisation and temperature scaling reduce **nothing** once the attacker sees through them; they only
  *look* effective under transferred attacks — exactly the trap the earlier version of this project fell into.
- Under a minimum-distance attacker, **every** configuration is evaded at 89–95%: the hybrid's advantage
  disappears (94.31% vs 94.62% undefended, well inside one std). Robustness claims in this repository are
  therefore threat-model-bounded, not general.

### End-to-end latency (single packet: preprocessing → sanitizer → model)

| Configuration | Median | p95 | Throughput |
| :--- | :---: | :---: | :---: |
| Baseline DNN, scikit-learn preprocessing path | 0.973 ms | 1.305 ms | 994 ± 115 samples/s |
| Hybrid, scikit-learn preprocessing path | 1.016 ms | 1.311 ms | 953 ± 63 samples/s |
| Baseline DNN, **vectorised fast path** | **0.106 ms** | 0.180 ms | **8,446 ± 1,285 samples/s** |
| Hybrid, **vectorised fast path** | **0.124 ms** | 0.187 ms | **7,497 ± 907 samples/s** |

Measured with `torch.set_num_threads(1)`, 50 warm-up runs then 1000 timed single-packet runs, on a
2-vCPU Xeon sandbox (the table shows the mean of the per-run medians; `results/summary.json` holds
mean ± std). The per-packet `sklearn` transform dominates the scikit-learn path, which is why
`FastPacketPreprocessor` re-implements the same scaler + one-hot transform with vectorised NumPy (parity to
the `sklearn` transform is unit-tested). On the fast path the 1,000 pps target is met with a 7.5–8.4×
margin and the 50 ms budget by two orders of magnitude; the scikit-learn path is borderline (953–994
samples/s, i.e. ≈1× the target). Latency is machine-dependent: an earlier sandbox measured 1.18 ms /
827 samples/s for the same scikit-learn path and 0.18 ms / 5,228 samples/s for the fast path, with
identical measurement settings. The earlier "700k–1M PPS" figures only timed the batched model forward
pass and remain withdrawn.

---

## Failure Analysis (what does not work, and why)

### 1. The exploratory generator is unusable as evidence

The generator in `src/attacks/generate_attacks.py` is a **gradient-based perturbation generator with no
discriminator** — it is not a GAN, and it is reported only as `gradient_generator_exploratory`.
Its per-seed behaviour on the undefended DNN and retrained against the hybrid:

| Seed | ASR on undefended DNN | ASR when retrained against the hybrid |
| :--- | :---: | :---: |
| 42 | 98.48% | 0.00% |
| 43 | 8.12% | 55.20% |
| 44 | 99.68% | 19.75% |
| 45 | 26.31% | 70.51% |
| 46 | 0.00% | 60.25% |
| 47 | 0.00% | 0.00% |

The generator either collapses to near-clean inputs (ASR ≈ 0, everything still detected) or finds a
degenerate perturbation that fools the model. The aggregate (38.76 ± 47.70%) is meaningless. The previous
results file reported 0.00% (undefended) vs 100.00% (defended) — a complete reversal in which the "attack"
was strongest against the *defended* model. **A generator that fails to optimise is not evidence of
robustness**, so its 0% entries are never read as defense success. It is kept for reference only.

### 2. Gradient masking: sanitizer and temperature scaling

- Quantisation to a 0.05 grid changes essentially nothing under a BPDA-aware attacker
  (adaptive 9.44% vs 9.18% undefended at FGSM ε=0.05; 16.55% vs 16.21% at PGD ε=0.10 — i.e. within noise,
  and slightly *worse*). Adding an expectation-over-transformation attacker that averages gradients over
  5 dither draws does not change that (EOT-PGD 16.23% on the sanitizer, 12.75% on the hybrid, versus
  12.85% for plain adaptive PGD). The quantiser's gradient is not the obstacle; the attack simply does not
  need it.
- Temperature scaling fitted on the validation split converges to T = 1.0 for the undefended DNN in every
  seed. Temperature scaling is a monotone transform of the logits: it cannot change argmax predictions, so
  its adaptive ASR is **bitwise identical** to the undefended model in all six seeds. The old
  "defensive distillation, T = 5.0" claim was a misnomer.
- The one honest distillation experiment (teacher→student soft labels) is *no better than the baseline*
  and slightly worse at large epsilon (26.05% vs 25.88% at FGSM ε=0.20; 15.55% vs 16.21% at PGD ε=0.10).
- Transferred attacks make every defense look strong (hybrid: 17.80% adaptive vs 6.47% transferred at
  FGSM ε=0.20, a 2.8× gap). This is the gradient-masking illusion that the earlier version of this
  repository reported as defense success.

### 3. Adversarial training helps only inside the ε-ball it was trained on

Best-case improvement from the hybrid at FGSM ε=0.20 is 25.88% → 17.80% (≈31% relative), while clean
accuracy on the same subset is unchanged-to-better (79.23 ± 1.31% undefended vs 80.45 ± 1.43% hybrid).
At PGD ε=0.10 the improvement is 16.21% → 12.85%. But an attacker who is allowed to leave the ε-ball and
minimise distance instead (C&W, no L∞ cap beyond `[0, 1]`) evades 94.31% of the hybrid's clean-detected
attacks — statistically indistinguishable from the undefended model (94.62%). **Multi-ε adversarial
training buys bounded-perturbation robustness only.**

### 4. The LSTM is still seed-sensitive

The recurrent baseline now trains for 4 epochs with gradient clipping (max L2 norm 1.0, batch 256), which
removed the catastrophic runs of the earlier protocol but did not make it stable:

| Seed | Val accuracy | Test accuracy | Test recall | Test FPR |
| :--- | :---: | :---: | :---: | :---: |
| 42 | 91.16% | 77.07% | 60.95% | 1.63% |
| 43 | 93.90% | 82.66% | 78.13% | 11.37% |
| 44 | 84.83% | 66.00% | 40.47% | 0.28% |
| 45 | 94.91% | 80.71% | 71.95% | 7.70% |
| 46 | 95.64% | 80.25% | 71.60% | 8.32% |
| 47 | 96.20% | 73.77% | 61.38% | 9.87% |

The architecture encodes the 122 features as a 122-step sequence with one input channel, so perturbations
to the 38 numeric features occupy the earliest time steps and are largely washed out by the final hidden
state; its cross-model transfer numbers (in `results/seed_*.json → transferability`) are a property of that
encoding, not evidence of robustness. Treated as a baseline only.

### 5. ART's C&W is weaker than an in-loop C&W

On the same 600-sample subset the post-hoc ART C&W reaches 71.03 ± 8.66% ASR, while the in-loop
implementation reaches 99.75 ± 0.60% (94.62 ± 2.85% once packet realisability is enforced). The difference
is algorithmic, not noise: ART optimises unconstrained features and then masks the immutable ones, so a
large part of its effort is discarded (and ≈385 integer-field violations survive), whereas the in-loop
attack is projected every step. Reported side by side so the magnitude of that methodological choice is
visible.

---

## Repository structure

```text
├── run_pipeline.py                    # orchestrator (seeds, split, attacks, defenses, latency)
├── src/
│   ├── utils/seeding.py               # deterministic seeding for all libraries
│   ├── preprocessing/nsl_kdd.py       # leakage-free split, transforms, constraint mask,
│   │                                  # realisability projection, fast per-packet preprocessor
│   ├── models/architectures.py        # RF, DNN, 1D-CNN, LSTM
│   ├── models/train_baseline.py       # baseline training/evaluation helpers (+ grad clipping)
│   ├── attacks/generate_attacks.py    # targeted FGSM/PGD (+realisable, +EOT), in-loop C&W, noise, generator
│   ├── defenses/hybrid_defense.py     # sanitizer (+BPDA +EOT/dither), temperature scaling, adversarial training
│   ├── defenses/distillation.py       # true teacher→student distillation
│   └── evaluation/
│       ├── evaluate_pipeline.py       # conditional ASR metrics, end-to-end latency (2 paths)
│       ├── summarize_results.py       # seed aggregation → summary.json / tables
│       ├── evaluate_transferability.py# transferability heatmap from results JSON
│       └── generate_visualizations.py # result plots from results JSON
├── tests/                             # pytest suite (preprocessing, masking, realisability, metrics,
│                                      # seeds, aggregation/CI, results-schema contract)
├── Makefile                           # venv / data / seeds / plots / test / audit / verify targets
├── scripts/audit_numbers.py           # provenance check: docs numbers vs results/*.json
├── models_saved/                      # per-seed checkpoints (gitignored) + legacy checkpoints
├── results/                           # seed_*.json, summary.json, summary_tables.md, plots, latex
├── requirements.txt                   # pinned
├── LICENSE                            # MIT
└── .github/workflows/tests.yml         # CI: install deps + pytest
```

## Reproducibility

- Every run is driven by one seed (`--seed`), applied to Python/NumPy/PyTorch, DataLoader shuffling,
  model initialisation, the train/validation split, the evaluation subset, PGD random starts, C&W
  initialisation and the EOT dither sequence.
- `results/seed_<seed>.json` records the full configuration, the subset indices, the realisability flags,
  `attack_source`, `integer_field_violations` and the conditional-metric components for every attack;
  `results/summary.json` aggregates seeds with mean ± std.
- Checkpoints are cached per seed and protocol (`models_saved/seed_<seed>/*.meta.json`); a cached model is
  reused only if its metadata matches exactly, so changing the protocol forces retraining.
- Dependencies are pinned with `==` in `requirements.txt` (the unused `tensorflow`, `foolbox`,
  `torchvision` and `tqdm` entries were removed after verifying nothing imports them).
- `pytest` (37 tests) covers: 122-dimensional leakage-free preprocessing, unit-interval scaling,
  fast-path/`sklearn` transform parity, immutable-feature preservation after constrained PGD/FGSM,
  the realisability projection (integer rounding, zero violations, eps-ball compliance, gradient flow
  through the dithered sanitizer), the conditional ASR (hand-computed 40/80 → 0.50) with FNR reported
  separately, seed-to-seed reproducibility of trained model predictions, the aggregation layer
  (mean/std/bootstrap CI, missing values, Markdown/LaTeX rendering), a contract test on the committed
  results JSON (required keys, targeted attacks, zero integer violations for realisable attacks,
  adaptive + transferred attack for every configuration) and a **documentation audit**
  (`scripts/audit_numbers.py`, also exposed as `make audit`) that fails if any number in this README or in
  the slide outline cannot be found in `results/*.json`.

## Citation & report

- `IMPROVEMENT_REPORT.md` — bug-by-bug changelog with before/after values and unresolved items.
- `results/summary_tables.md`, `results/latex_tables.tex` — generated result tables.
- `presentation_slide_deck_outline.md` — slide deck outline (kept in sync with these results).
