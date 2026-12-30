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
the attacker is **adaptive**. It reports both the corrected conditional attack-success metric and the
older unconditional evasion metric, and it is explicit about which defenses only produce gradient
masking.

Every number in this README comes from `results/seed_{42,43,44}.json` (aggregated by
`src/evaluation/summarize_results.py` into `results/summary.json` and `results/summary_tables.md`).
Nothing is hand-edited; the pipeline is the only writer of result files.

---

## Scope & limitations (read before citing any number)

- **Feature-space evaluation only.** Attacks perturb the 122-dimensional preprocessed feature vector.
  The 90 immutable protocol/service/flag features are held fixed, but no attack is converted back into
  bytes on the wire; feasibility as an actual sequence of network packets is **not** demonstrated.
- **NSL-KDD is dated.** It is a 2009 re-release of KDD'99 with known duplicate/age issues. Test-set
  accuracy around 78–80% reflects concept drift and unseen attack classes, not model weakness.
- **Single-binary task.** Only Normal vs Attack is attacked. The 5-class macro labels are preprocessed
  but not used by the pipeline.
- **The "defense" is not a guarantee.** The best configuration lowers adaptive ASR by roughly a factor
  of 1.6–2 at large epsilon; it does not make the detector robust. See [Failure Analysis](#failure-analysis-what-does-not-work-and-why).
- **Latency is measured on a 2-vCPU cloud sandbox**, not on commodity router hardware.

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

# 3. Full pipeline, three seeds + summary  (~9 min per seed on 2 CPU cores)
python run_pipeline.py --seeds 42 43 44 --summarize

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

### Targeted attacks with in-loop constraints

FGSM, PGD and C&W are **targeted**: they minimise the loss of the *Normal* class (label 0), i.e. they
try to make malicious traffic look benign (`attack_targeted: true`, `target_class: 0` in the results).
Every PGD iteration projects onto the valid traffic set **inside the loop**: clip to `[0, 1]`, project
into the L∞ ball around the clean input, then restore the 90 immutable features to their clean values
(bitwise). Random Gaussian noise with the same sigma is reported as a control.

### ASR definition (corrected)

- **Eligible set** = attack samples (`y_true == 1`) that the model detects as Attack on the **clean** input.
- **ASR** = fraction of the eligible set that is labelled Normal on the **adversarial** input
  (`asr`, `attack_success_rate_percent`, `n_eligible`, `n_flipped`).
- The old unconditional metric (fraction of *all* attack samples labelled Normal) is still reported as
  `fnr` / `evasion_rate_percent`. It is **not** ASR: it counts samples the detector already missed.

### Defense configurations

| Config | What it is |
| :--- | :--- |
| `adversarial_training` | DNN retrained on 12k clean + FGSM (ε=0.01, 0.05) + PGD (ε=0.10) examples generated from the **train** split |
| `input_sanitizer` | baseline DNN + quantisation of mutable features to a 0.05 grid |
| `temperature_scaled` | baseline DNN with temperature fitted on the validation split (calibration only) |
| `distilled_student` | true teacher→student soft-label distillation (`src/defenses/distillation.py`) |
| `hybrid_at_sanitizer` | adversarial training on **sanitised** clean+adversarial data, sanitised at test time, temperature-scaled |

Each configuration is attacked twice: with **fresh adaptive** white-box attacks generated against that
exact configuration (`attack_source: "adaptive_on_defense"`, with a straight-through estimator (BPDA)
through the quantiser), and with the attacks generated against the **undefended** DNN
(`attack_source: "undefended"`). The gap between the two is the size of the gradient-masking illusion.
Clean and adversarial training halves are sanitised identically.

---

## Results (mean ± std over seeds 42, 43, 44)

Reproduced verbatim in [`results/summary_tables.md`](./results/summary_tables.md); full JSON in
[`results/summary.json`](./results/summary.json).

### Clean performance

| Model | Validation accuracy | Test accuracy | Test attack recall | Test FPR |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest | 99.78 ± 0.01% | 77.71 ± 0.61% | 62.92 ± 1.05% | 2.73 ± 0.04% |
| DNN | 99.46 ± 0.08% | 79.16 ± 0.37% | 67.86 ± 0.96% | 5.90 ± 2.12% |
| 1D-CNN | 98.56 ± 0.38% | 72.57 ± 1.41% | 57.31 ± 2.70% | 7.27 ± 0.30% |
| LSTM | 86.77 ± 6.55% | 76.86 ± 4.73% | 69.41 ± 10.95% | 13.30 ± 16.97% |

### Undefended DNN under targeted attacks (n = 2500 test subset)

| Attack | Accuracy | ASR (conditional) | FNR (legacy) |
| :--- | :---: | :---: | :---: |
| FGSM ε=0.01 | 77.72 ± 0.85% | 4.07 ± 0.97% | 34.97 ± 1.27% |
| FGSM ε=0.05 | 75.92 ± 1.42% | 10.34 ± 0.69% | 39.22 ± 1.15% |
| FGSM ε=0.10 | 74.57 ± 1.47% | 14.86 ± 0.90% | 42.28 ± 1.25% |
| FGSM ε=0.20 | 71.13 ± 0.73% | 27.02 ± 1.93% | 50.50 ± 1.92% |
| PGD ε=0.05 (10 steps) | 75.75 ± 1.38% | 10.75 ± 0.78% | 39.50 ± 0.99% |
| PGD ε=0.10 (10 steps) | 74.33 ± 1.55% | 15.57 ± 1.33% | 42.76 ± 1.61% |
| C&W L2 (200-sample subset) | 54.67 ± 5.01% | 68.17 ± 10.90% | 77.84 ± 7.37% |
| Gaussian noise, σ=0.05 (**control**) | 74.92 ± 1.64% | 1.50 ± 0.40% | — |
| Gaussian noise, σ=0.10 (**control**) | 71.55 ± 2.20% | 1.99 ± 0.41% | — |

At matching magnitude the gradient attacks flip roughly 7× more clean-detected attacks than Gaussian
noise (FGSM ε=0.05: 10.34% vs 1.50%; FGSM ε=0.10: 14.86% vs 1.99%), so the effect is not generic
perturbation.

### Defense configurations under adaptive vs transferred attacks

| Config | Attack | Adaptive ASR | Transferred ASR | Adaptive accuracy |
| :--- | :--- | :---: | :---: | :---: |
| none (undefended) | FGSM ε=0.05 | 10.34 ± 0.69% | — | 75.92 ± 1.42% |
| none (undefended) | PGD ε=0.10 | 15.57 ± 1.33% | — | 74.33 ± 1.55% |
| adversarial training | FGSM ε=0.05 | 8.70 ± 2.14% | 3.00 ± 1.29% | 77.51 ± 0.54% |
| adversarial training | PGD ε=0.10 | 13.02 ± 2.48% | 5.08 ± 0.73% | 75.83 ± 0.60% |
| input sanitizer | FGSM ε=0.05 | 10.62 ± 1.39% | 10.69 ± 1.21% | 75.95 ± 1.49% |
| input sanitizer | PGD ε=0.10 | 15.97 ± 1.78% | 15.79 ± 1.74% | 74.31 ± 1.52% |
| temperature scaling | PGD ε=0.10 | 15.57 ± 1.33% | 15.57 ± 1.33% | 74.33 ± 1.55% |
| distilled student | PGD ε=0.10 | 15.87 ± 3.89% | 13.58 ± 3.03% | 73.99 ± 1.71% |
| **hybrid (AT + sanitizer + T)** | FGSM ε=0.05 | **8.10 ± 2.69%** | 3.73 ± 1.39% | 77.75 ± 1.65% |
| **hybrid (AT + sanitizer + T)** | FGSM ε=0.20 | **16.97 ± 3.41%** | 6.61 ± 2.91% | 75.03 ± 1.66% |
| **hybrid (AT + sanitizer + T)** | PGD ε=0.10 | **12.73 ± 4.05%** | 5.32 ± 1.01% | 76.09 ± 1.85% |
| **hybrid (AT + sanitizer + T)** | C&W L2 | **20.88 ± 4.02%** | — | 73.83 ± 3.25% |

Reading: only adversarial training (alone or inside the hybrid) reduces adaptive ASR, and only by
~15–40% relative. Quantisation and temperature scaling reduce nothing once the attacker is allowed to
see through them — but they *look* effective under transferred attacks, which is exactly the trap the
previous version of this project fell into.

### End-to-end latency (single packet: preprocessing → sanitizer → model)

| Configuration | Median | p95 | Throughput |
| :--- | :---: | :---: | :---: |
| Baseline DNN | 1.61 ms | 2.10 ms | 647 samples/s |
| Hybrid (sanitizer + model) | 1.73 ms | 2.27 ms | 602 samples/s |

Measured with `torch.set_num_threads(1)`, 50 warm-up runs then 1000 timed single-packet runs, on a
2-vCPU Xeon sandbox (the table shows the mean of the per-run medians; `results/summary.json` holds
mean ± std). The 50 ms per-packet budget is met with a wide margin; **the 1,000 pps target is not met**
(≈2 ms/packet ≈ 600 pps). The per-packet scikit-learn transform dominates the path — a production
deployment would need a precompiled one-hot/scaler path. The earlier "700k–1M PPS" figures only timed
the batched model forward pass and are withdrawn.

---

## Failure Analysis (what does not work, and why)

### 1. The exploratory generator's "failure" is not a defense win

The generator in `src/attacks/generate_attacks.py` is a **gradient-based perturbation generator with no
discriminator** — it is not a GAN, and it is reported only as `gradient_generator_exploratory`.
It is also unstable across seeds:

| Seed | ASR on undefended DNN | ASR when retrained against the hybrid |
| :--- | :---: | :---: |
| 42 | 98.48% | 0.00% |
| 43 | 8.12% | 55.20% |
| 44 | 99.68% | 19.75% |

The previous results file reported 0.00% (undefended) vs 100.00% (defended), i.e. a complete reversal
in which the "attack" was strongest against the *defended* model. Under the corrected protocol the
reversal no longer reproduces: the numbers swing with the seed because the generator either collapses to
near-clean inputs (ASR ≈ 0, all samples detected) or finds a degenerate perturbation. **A generator that
fails to optimise is not evidence of robustness**, and its 0% entries must not be read as defense
success. It is kept for reference and excluded from every robustness conclusion.

### 2. Gradient masking: sanitizer and temperature scaling

- Quantisation to a 0.05 grid changes nothing under a BPDA-aware attacker
  (adaptive ASR 10.62% vs 10.34% undefended at FGSM ε=0.05; 15.97% vs 15.57% at PGD ε=0.10 — i.e.
  within noise, and occasionally slightly *worse*).
- Temperature scaling fitted on the validation split converges to T = 1.0 for the undefended DNN in all
  three seeds (T = 1.5 for one hybrid run). Temperature scaling is a monotone transform of the logits:
  it cannot change argmax predictions, so its adaptive ASR is **bitwise identical** to the undefended
  model. The old "defensive distillation, T = 5.0" claim was a misnomer: nothing was distilled, and the
  fixed T provided no robustness.
- The one honest distillation experiment (teacher→student soft labels) is *worse than the baseline* at
  large epsilon (adaptive ASR 24.67% vs 27.02% at FGSM ε=0.20 — within one std; 15.87% vs 15.57% at PGD
  ε=0.10). Distillation does not harden this model.
- Transferred attacks make every defense look strong (adaptive-vs-transferred gap of 2–3×). This is the
  gradient-masking illusion that the earlier version of this repository reported as defense success.

### 3. Adversarial training helps, but only modestly

Best-case improvement from the hybrid at FGSM ε=0.20: adaptive ASR 27.02% → 16.97% (≈37% relative), with
clean accuracy on the same subset essentially unchanged (79.17 ± 1.10% undefended vs 80.76 ± 1.70% hybrid;
adversarial training alone: 79.96 ± 0.17%). At PGD ε=0.10 the improvement is 15.57% → 12.73%, which
overlaps within one standard deviation. There is no configuration in this repository that survives an
adaptive attacker.

### 4. LSTM transfer numbers are an architecture artefact

The LSTM encodes the 122 features as a 122-step sequence with one input channel, so perturbations to the
38 numeric features (32 of them mutable) occupy the earliest time steps and are largely washed out by the
final hidden state; under some seeds its predictions do not change at all between clean and attacked
inputs, and under another seed its clean FPR is 32.7%. Its cross-model transfer numbers (in
`results/seed_*.json → transferability`) should be read as a property of that encoding, not as evidence of
robustness. The LSTM is also the least stable baseline across seeds (validation accuracy 86.77 ± 6.55%).

### 5. C&W remains the strongest attack

Targeted C&W L2 evades 68.17 ± 10.90% of clean-detected attacks on the undefended model and
20.88 ± 4.02% on the hybrid, on a small subset (≈80 eligible samples), so those intervals are wide. Its
perturbations are still projected post-hoc onto the constraint set (documented in
`generate_cw_attacks`), unlike FGSM/PGD.

---

## Repository structure

```text
├── run_pipeline.py                    # orchestrator (seeds, split, attacks, defenses, latency)
├── src/
│   ├── utils/seeding.py               # deterministic seeding for all libraries
│   ├── preprocessing/nsl_kdd.py       # leakage-free split, transforms, constraint mask
│   ├── models/architectures.py        # RF, DNN, 1D-CNN, LSTM
│   ├── models/train_baseline.py       # baseline training/evaluation helpers
│   ├── attacks/generate_attacks.py    # targeted FGSM/PGD (in-loop projection), C&W, noise control, generator
│   ├── defenses/hybrid_defense.py     # sanitizer (+BPDA), temperature scaling, adversarial training
│   ├── defenses/distillation.py       # true teacher→student distillation
│   └── evaluation/
│       ├── evaluate_pipeline.py       # conditional ASR metrics, end-to-end latency
│       ├── summarize_results.py       # seed aggregation → summary.json / tables
│       ├── evaluate_transferability.py# transferability heatmap from results JSON
│       └── generate_visualizations.py # result plots from results JSON
├── tests/                             # pytest suite (preprocessing, masking, metrics, seeds)
├── models_saved/                      # per-seed checkpoints (gitignored) + legacy checkpoints
├── results/                           # seed_*.json, summary.json, summary_tables.md, plots, latex
├── requirements.txt                   # pinned
├── LICENSE                            # MIT
└── .github/workflows/tests.yml         # CI: install deps + pytest
```

## Reproducibility

- Every run is driven by one seed (`--seed`), applied to Python/NumPy/PyTorch, DataLoader shuffling,
  model initialisation, the train/validation split, the evaluation subset and PGD random starts.
- `results/seed_<seed>.json` records the full configuration, the subset indices and `attack_source` for
  every attack; `results/summary.json` aggregates seeds with mean ± std.
- Dependencies are pinned with `==` in `requirements.txt` (the unused `tensorflow`, `foolbox`,
  `torchvision` and `tqdm` entries were removed after verifying nothing imports them).
- `pytest` covers: 122-dimensional leakage-free preprocessing, unit-interval scaling, immutable-feature
  preservation after constrained PGD/FGSM, the conditional ASR (hand-computed 40/80 → 0.50) with FNR
  reported separately, and seed-to-seed reproducibility of trained model predictions.

## Citation & report

- `IMPROVEMENT_REPORT.md` — bug-by-bug changelog with before/after values and unresolved items.
- `results/summary_tables.md`, `results/latex_tables.tex` — generated result tables.
- `presentation_slide_deck_outline.md` — slide deck outline (kept in sync with these results).
