# Improvement Report — methodology fixes (`improve/v1`)

Scope: the adversarial-robustness NIDS project (NSL-KDD, PyTorch + scikit-learn + IBM ART).
Every value below was produced by an executed run of this repository:

- **before** values: the pre-fix results file as committed at `d24df9b`, preserved verbatim at
  `results/legacy_pre_fix_results.json` (the pipeline mirrors its latest run to
  `results/capstone_pipeline_results.json`, which is now a copy of the last seed and must not be used as a
  baseline).
- **after** values: `results/seed_{42,43,44,45,46,47}.json` aggregated by
  `src/evaluation/summarize_results.py` into `results/summary.json` (mean ± std over 6 seeds), produced by
  `run_pipeline.py --seeds 42 43 44 45 46 47 --summarize`.

One deviation from the original brief: the work is on the session branch
`arena/d711dd37-adversarial-robustness-nids` (branch creation is fixed by the environment), with the
requested phase commits and messages on that branch instead of a new `improve/v1` branch.

---

## 1. Bug → fix → files → before/after

### 1.1 Validation leakage (models trained on the rows they were "validated" on)
- **Bug:** `run_pipeline.py` fitted RF/DNN/CNN/LSTM on the full `X_train`, then scored a 20% slice of that
  same `X_train` and reported it as holdout accuracy. The encoder/scaler were also fitted on the whole
  `KDDTrain+` file before any split existed.
- **Fix:** KDDTrain+ is split into train/validation (85/15, stratified, seeded) *before* any transformer is
  fitted; the encoder/scaler are fitted on the 107,077 train rows only; models train on that portion;
  clean metrics are reported as `validation_split` (old `holdout_val_accuracy` key removed) plus the
  disjoint `test` split.
- **Files:** `src/preprocessing/nsl_kdd.py`, `run_pipeline.py`.
- **Before → after:** RF "holdout" accuracy 0.9990 → validation-split accuracy **0.9978 ± 0.0002**;
  DNN 0.9964 → **0.9945 ± 0.0006**. Test accuracy is unchanged in nature (RF 0.7734 → 0.7780 ± 0.0105;
  DNN 0.7987 → 0.7923 ± 0.0131), which is expected: KDDTest+ was always disjoint.

### 1.2 No seed control
- **Bug:** only `train_test_split(random_state=42)` and the RF were seeded; weight initialisation,
  DataLoader shuffling, adversarial-training shuffles, PGD random starts and the evaluation subset were not.
- **Fix:** `src/utils/seeding.py::set_seed` (Python/NumPy/PyTorch/CUDA, cuDNN deterministic) called at
  entry and before each model fit; seeded `torch.Generator` for every shuffling DataLoader; seeded PGD
  random start, C&W initialisation, EOT dither stream and evaluation subset.
- **Files:** `src/utils/seeding.py` (new), `run_pipeline.py`, `src/attacks/generate_attacks.py`,
  `src/defenses/hybrid_defense.py`.
- **Verification:** `tests/test_seeds.py`; a re-run of seed 42 from cached checkpoints reproduced every
  metric in `results/seed_42.json` bitwise (only wall-clock latency entries move).

### 1.3 "ASR" was really FNR
- **Bug:** `compute_metrics` defined ASR = fraction of *all* attack samples predicted Normal. Attacks that
  the detector already missed counted as attack successes.
- **Fix:** ASR is now conditional on the **eligible** set (attack samples detected on clean input):
  `asr = n_flipped / n_eligible`, reported together with `n_eligible`, `n_flipped`, `clean_recall`,
  `robust_recall`, `fpr_clean`, `fpr_adv`. The old unconditional metric is kept as `fnr` /
  `evasion_rate_percent`.
- **Files:** `src/evaluation/evaluate_pipeline.py`.
- **Before → after (FGSM ε=0.05):** old "ASR" 16.10% (a single unconditional number) → ASR 9.18 ± 1.87%
  with FNR 38.73 ± 1.47% reported separately. The two definitions are not interchangeable; both are now
  in the JSON, and the README defines them.

### 1.4 Attacks were untargeted (`y=None`)
- **Bug:** FGSM/PGD maximised classification error; the paper/tables implied evasion of malicious traffic.
- **Fix:** all attacks are targeted at the Normal class (`attack_targeted: true`, `target_class: 0`).
  FGSM/PGD are custom PyTorch implementations of the targeted loss, C&W uses a targeted margin in tanh
  space, and ART C&W is kept only as a comparison.
- **Files:** `src/attacks/generate_attacks.py`, `run_pipeline.py`.
- **Before → after (undefended DNN):** FGSM ε=0.20 accuracy 48.20% (untargeted, also destroys benign
  traffic) → 71.38 ± 1.51% with ASR 25.88 ± 2.75%. PGD ε=0.10: 52.56% → 74.35 ± 1.48%, ASR 16.21 ± 1.80%.
  The accuracy-drop numbers got "better" because the attack now pursues the correct objective; the evasion
  numbers are the comparable quantity.

### 1.5 Post-hoc constraint projection
- **Bug:** `apply_traffic_constraints` was applied *after* ART generated the perturbation, so the
  optimisation never respected the mask/box/ε-ball.
- **Fix:** for PGD the projection (box → ε-ball → immutable-restore) happens inside every iteration; FGSM
  projects its single step; the new in-loop C&W projects every Adam step. `apply_traffic_constraints`
  remains as a helper for the legacy ART path (documented).
- **Files:** `src/attacks/generate_attacks.py`.
- **Verification:** `tests/test_masking.py` asserts bitwise-identical immutable features, `[0, 1]` bounds and
  the ε-ball after constrained PGD/FGSM; `tests/test_realisability.py` asserts the same plus the
  realisability projection.
- **Quantified by the ART-vs-in-loop comparison (§1.15):** the post-hoc ART C&W reaches 71.03 ± 8.66% ASR,
  the in-loop C&W 99.75 ± 0.60% on the same 600-sample subset.

### 1.6 Non-adaptive defense evaluation (gradient masking sold as robustness)
- **Bug:** attacks were generated once against the undefended DNN and then evaluated on the sanitised /
  adversarially trained model. The 0.05 quantiser also produces zero gradients, so white-box attacks broke.
- **Fix:** every defense configuration is attacked **fresh** (`attack_source: "adaptive_on_defense"`) *and*
  with the undefended-model attacks (`attack_source: "undefended"`). The sanitizer exposes a
  straight-through estimator (BPDA) so gradients flow through rounding, plus an expectation-over-
  transformation (EOT) variant that averages gradients over 5 dither draws.
- **Files:** `src/defenses/hybrid_defense.py`, `run_pipeline.py`.
- **Before → after:** old "defended" accuracy at FGSM ε=0.20 was 78.60% (blocked-gradient evaluation).
  Adaptive hybrid: accuracy 74.51 ± 1.33%, ASR **17.80 ± 2.73%** vs transferred ASR 6.47 ± 3.16%. The
  transferred number reproduces the old illusion; the adaptive number is the real robustness.

### 1.7 `DistilledModel` was not distillation
- **Bug:** `DistilledModel` divided logits by a fixed T=5.0 and was documented as "defensive distillation".
- **Fix:** renamed `TemperatureScaledModel`; T is now fitted on the validation split (grid search on NLL)
  and the README documents it as calibration with **no** robustness effect (it cannot change argmax).
  A true teacher→student soft-label distillation is implemented separately in `src/defenses/distillation.py`
  and evaluated adaptively. A deprecated alias `DistilledModel = TemperatureScaledModel` remains for
  backwards compatibility only.
- **Files:** `src/defenses/hybrid_defense.py`, `src/defenses/distillation.py` (new), `run_pipeline.py`.
- **Before → after:** fixed T=5.0 "distillation" claiming +26–30% recovery → fitted T = 1.0 for the baseline
  DNN in all six seeds, adaptive ASR identical to the undefended model (16.21 ± 1.80% at PGD ε=0.10).
  Real distillation: 15.55 ± 2.66% — no improvement.

### 1.8 "IDS-GAN" is a generator without a discriminator, and its reported reversal was an artefact
- **Bug:** the module advertised a GAN and reported ASR 0.00% (baseline) vs 100.00% (defended), i.e. the
  attack worked only against the defended model.
- **Fix:** renamed to gradient-based perturbation generator, results key `gradient_generator_exploratory`,
  excluded from all robustness conclusions, and documented in the README "Failure Analysis".
- **Files:** `src/attacks/generate_attacks.py`, `run_pipeline.py`, `README.md`.
- **Before → after (per seed, undefended / hybrid):** 0.00% / 100.00% → 98.48 / 0.00 (seed 42),
  8.12 / 55.20 (43), 99.68 / 19.75 (44), 26.31 / 70.51 (45), 0.00 / 60.25 (46), 0.00 / 0.00 (47).
  The reversal is seed-dependent optimisation noise, not a defense property, and is now reported as such.
  Aggregate (38.76 ± 47.70%) is quoted only to show how meaningless the aggregate is.

### 1.9 Single-epsilon adversarial training
- **Bug:** AT used one FGSM ε=0.05 batch; the sanitizer was applied to the adversarial half only.
- **Fix:** `ADVERSARIAL_TRAINING_EPSILONS = [0.01, 0.05, 0.10]` (FGSM, FGSM, PGD) generated from the train
  split; hybrid AT sanitises clean and adversarial halves identically; an unsanitised AT model is kept as
  its own configuration so train/test distributions match in both cases.
- **Files:** `run_pipeline.py`, `src/defenses/hybrid_defense.py`.
- **Before → after:** old defended accuracy plateau ~78.6–80.4% at all ε → adaptive ASR 3.06 ± 1.81%
  (ε=0.01) → 17.66 ± 2.64% (ε=0.20), degrading monotonically as it should. §1.16 shows the limit of this fix.

### 1.10 Misleading latency / throughput
- **Bug:** only a batched model forward pass was timed, then divided to report 705,168 / 1,000,700 PPS.
- **Fix:** `benchmark_end_to_end_latency` times scaler + one-hot + (sanitizer) + model per packet, 50 warm-up
  runs, 1000 measured runs, `torch.set_num_threads(1)`, median/p95 and true throughput. In round 2 a
  vectorised preprocessing path (`FastPacketPreprocessor`) was added and both paths are benchmarked.
- **Files:** `src/evaluation/evaluate_pipeline.py`, `src/preprocessing/nsl_kdd.py`, `run_pipeline.py`.
- **Before → after:** 0.3450 ms / 705,168 PPS (model-only) → scikit-learn path median **0.973 ms**, p95
  **1.305 ms**, **994 ± 115 samples/s**; fast path median **0.106 ms**, p95 **0.180 ms**,
  **8,446 ± 1,285 samples/s** (baseline DNN). Hybrid: 1.016 ms / 953 ± 63 vs 0.124 ms / 7,497 ± 907.
  The 1,000 pps target is met on the fast path (7.5–8.4×) and is borderline (≈1×) on the scikit-learn path.
  Latency is machine-dependent: the previous sandbox measured 1.176 ms / 827 samples/s and 0.177 ms /
  5,228 samples/s for the same code; both runs are kept in the record (§1.20).

### 1.11 Biased evaluation subset
- **Bug:** `X_test[:2500]` took the first 2500 rows of KDDTest+, which are ordered by attack family.
- **Fix:** seeded `rng.choice` sample of 2500 rows; indices stored in `evaluation_subset.indices`.
- **Effect:** malicious fraction of the subset is now ~55–57% instead of the biased slice; eligible counts
  (`n_eligible` ≈ 946 for the ε-attacks, ≈78 for the 200-sample C&W subset) are reported with every ASR.

### 1.12 No random-noise control
- **Fix:** Gaussian noise control on the mutable features at σ = 0.05 / 0.10, stored under
  `random_noise_control` (undefended and hybrid).
- **Effect:** noise flips 1.37 ± 0.46% / 1.68 ± 0.44% of eligible attacks vs 9.18 ± 1.87% / 14.44 ± 2.19%
  for FGSM at the same magnitude (6.7× / 8.6×) — the attacks are not generic perturbation.

### 1.13 No multi-seed reporting, tests, CI, license, pinned deps
- **Fix:** `results/seed_{42..47}.json` + `results/summary.json` (mean ± std) + generated Markdown/LaTeX
  tables; `tests/` (23 tests) + `pytest.ini`; `.github/workflows/tests.yml`; MIT `LICENSE`; pinned
  `requirements.txt` with the unused `tensorflow`, `foolbox`, `torchvision`, `tqdm` removed (verified by
  grep that nothing imports them); the non-existent "PyTorch 2.15" badge replaced by 2.5.1 and the MIT
  badge re-added after adding the license.
- **Files:** see commit `chore: seeds matrix, tests, license, pinned deps`.
- **Verification:** `pytest` → 23 passed (local and in a clean checkout).

### 1.14 Documentation that contradicted the code
Full rewrite of `README.md` (scope/limitations, methodology, generated tables, failure analysis,
reproducibility) and of `presentation_slide_deck_outline.md`. Claims corrected:

| Old claim | Corrected wording |
| :--- | :--- |
| "99.9% holdout validation accuracy" | 99.78 ± 0.02% on a genuinely held-out validation split (models never trained on it) |
| "ASR" = evasion over all attacks | ASR is conditional on clean-detected attacks; the unconditional number is `fnr` |
| "Hybrid defense restores accuracy to 80%+ (+30.4%)" | Hybrid lowers **adaptive** ASR from 25.88% to 17.80% at FGSM ε=0.20 (≈31% relative) |
| "Gradient masking / defensive distillation T=5.0" | Temperature scaling is calibration (fitted T=1.0); it changes no prediction and adds no robustness |
| "IDS-GAN" | Gradient-based perturbation generator (exploratory, no discriminator), excluded from conclusions |
| "0.34 ms, 700k–1M PPS, 146×/1000× above target" | 0.18 ms median on the vectorised path / 1.18 ms on the scikit-learn path; 4.5–5.2× above 1 kpps on the fast path, ~0.8× on the legacy path |
| "FGSM drops accuracy by 31.7%" | Untargeted attack; targeted evasion yields ASR 25.88% at ε=0.20 and accuracy 71.38% |
| "Transfer to RF drops accuracy to 47.2%" | RF 78.52% → 70.00% at FGSM ε=0.20 (seed 42, `transferability`) |
| "PyTorch 2.15" badge | PyTorch 2.5.1 |
| "Multi-dataset ingestion (NSL-KDD, UNSW-NB15, CICIDS2017)" | The pipeline evaluates NSL-KDD only; the other preprocessors are unused |
| Attacks "respect packet grammar / are unroutable if they violate constraints" | Perturbations respect the feature-level constraint set **and** (for the `realisable_*` variants) packet field types; wire-level feasibility is still not demonstrated |

### 1.15 C&W was under-optimised and post-hoc projected (round 2)
- **Bug:** the only C&W was IBM ART's, with 10 iterations and the immutability mask applied *after*
  optimisation; a first in-loop attempt with 30 steps at lr=0.01 in tanh space reached only 0.00–22% ASR
  and was effectively a broken attack (reported as 0% on the hybrid).
- **Fix:** `generate_cw_l2_inloop` — targeted C&W in tanh space, Adam (lr = 0.1, 100 steps, c = 10), with
  the full projection (box → immutable → realisability) applied inside the loop; an unbounded-L∞ classic
  C&W (only the `[0, 1]` box), exactly like ART's threat model. ART is retained as `cw_l2_art` for
  comparison. Every defense configuration is now also attacked with it (previously only the sanitizer and
  hybrid were).
- **Files:** `src/attacks/generate_attacks.py`, `run_pipeline.py`.
- **Before → after (undefended, 600-sample subset, ≈231 eligible):** ART 71.03 ± 8.66% → in-loop
  **99.75 ± 0.60%**; the initial 30-step tuning reached only 0–22%. Adaptive on the hybrid: 98.40 ± 1.70%.
- **Consequence:** no defense in the repository survives a minimum-distance attacker (see §1.16).

### 1.16 Defenses only help inside the ε-ball (round 2 finding)
- **Fix:** adaptive C&W is now run against every configuration (previously the adversarial-training,
  temperature-scaled and distilled configurations were evaluated only with ε-bounded attacks, which
  flattered them).
- **Files:** `run_pipeline.py`.
- **Effect (adaptive ASR, realisable in-loop C&W):** undefended 94.62 ± 2.85%, adversarial training
  92.75 ± 3.52%, sanitizer 94.40 ± 3.13%, temperature 94.62 ± 2.85%, distilled 89.42 ± 5.52%, hybrid
  94.31 ± 3.83%. Under ε-bounded attacks the hybrid is the best configuration (FGSM ε=0.05: 7.48% vs 9.18%
  undefended; ε=0.20: 17.80% vs 25.88%; PGD ε=0.10: 12.85% vs 16.21%). Both statements are now in the README.

### 1.17 Attacks were not packet-realisable (round 2)
- **Bug:** perturbations produced fractional values for integer count fields (`src_bytes`, `count`, …) and
  out-of-range values for rate fields, so they could not correspond to any packet header or flow record.
- **Fix:** `RealisabilityProjection` (17 mutable integer fields, 15 mutable rate fields) applies
  `round()` in raw units for count fields, clips rates to `[0, 1]`, keeps one-hots binary, and is available
  in NumPy and Torch (cached tables, differentiable through rounding via STE). It is applied every PGD step
  (`realisable_pgd_*`), every C&W step (`*_cw_l2_inloop_realisable`), and `integer_field_violations` is
  recorded per attack.
- **Files:** `src/preprocessing/nsl_kdd.py`, `src/attacks/generate_attacks.py`, `run_pipeline.py`.
- **Before → after:** 10,300–15,500 integer-field violations for unconstrained FGSM/PGD (of 2,500 × 17
  entries) → **0** for every realisable variant; ASR cost 16.21% → 15.40% (PGD ε=0.10) and
  99.75% → 94.62% (C&W). The attack survives the constraint, so earlier feature-space numbers were not an
  artefact of fractional counts.

### 1.18 No EOT attack (round 2)
- **Fix:** `sanitize_torch_eot` (subtractive-dither STE) + `EOT_SAMPLES = 5`; `_targeted_grad(eot_samples=)`
  averages the gradient over dither draws; results key `eot_pgd_eps_0.1`.
- **Files:** `src/defenses/hybrid_defense.py`, `src/attacks/generate_attacks.py`, `run_pipeline.py`.
- **Effect:** sanitizer 16.23 ± 1.83% vs 16.55 ± 1.79% for BPDA-only PGD ε=0.10; hybrid 12.75 ± 2.89% vs
  12.85 ± 2.88%. EOT does not make the quantiser harder to break — the honest negative result is now
  reported instead of being an untested gap.

### 1.19 Throughput and LSTM stability (round 2)
- **Throughput:** `FastPacketPreprocessor` re-implements the fitted scaler + one-hot vocabularies in
  vectorised NumPy; parity with `transform_features` is unit-tested (`test_fast_preprocessor_matches_sklearn_transform`).
  End-to-end: 994 ± 115 → **8,446 ± 1,285 samples/s** (baseline), 953 ± 63 → **7,497 ± 907 samples/s** (hybrid).
- **LSTM:** 4 epochs (was 2) + gradient clipping at L2 norm 1.0 + batch 256 (memory). Validation accuracy
  86.77 ± 6.55% → **92.78 ± 4.28%**, test recall 69.41 ± 10.95% → 64.08 ± 13.34%, test FPR 13.30 ± 16.97% →
  6.53 ± 4.52%. Catastrophic runs are gone but per-seed variance remains (test recall 40.47–78.13%): the
  architecture, not the optimiser, is the limiting factor, and this is documented as such.
- **Files:** `src/models/train_baseline.py`, `src/preprocessing/nsl_kdd.py`, `run_pipeline.py`.

### 1.20 Statistical reporting: bootstrap confidence intervals (round 3)
- **Gap:** every table reported mean ± std over six seeds, but with n = 6 the standard deviation alone is a
  poor guide to how well the mean is pinned down, and two configurations could be compared only by eye.
- **Fix:** `summarize_results._stat` now also stores a deterministic 95 % percentile bootstrap CI of the mean
  (`ci95_low`, `ci95_high`, 10,000 resamples, fixed RNG seed) for every aggregated metric; the Markdown
  tables print it for the clean and undefended-attack tables (wide tables stay mean ± std to remain
  readable), and `results/summary.json` carries it for every key.
- **Files:** `src/evaluation/summarize_results.py`, `tests/test_summarize.py`.
- **Effect:** e.g. DNN test accuracy 79.23 ± 1.31 % [78.27, 80.25]; undefended realisable C&W ASR
  94.62 ± 2.85 % [92.46, 96.55]; hybrid 94.31 ± 3.83 % [91.56, 97.08]. The hybrid-vs-undefended C&W difference (94.31 vs 94.62) is far inside
  these intervals, which is exactly why the report calls it "no gain" rather than a small gain.

### 1.21 C&W evaluation subset 200 → 600 samples (round 3)
- **Gap:** the strongest attack was measured on 200 samples (≈78 eligible), so its interval dominated the
  uncertainty of the whole study.
- **Fix:** `CW_SAMPLE_SIZE = 600` (≈231 eligible; the subset is the seeded prefix of the evaluation subset,
  so it remains reproducible). Cost: ≈3× the C&W runtime (≈15 s per configuration per seed).
- **Files:** `run_pipeline.py`.
- **Effect:** the undefended in-loop C&W interval narrows from 99.52 ± 1.18 to **99.75 ± 0.60**, and the
  realisable variant from 93.05 ± 3.85 to **94.62 ± 2.85**. No other metric moved, which also re-verified
  determinism of the attacks: FGSM/PGD/realisable-PGD/defense numbers are bitwise identical to the previous
  six-seed run.

### 1.22 Reproducibility tooling, extra figure and schema tests (round 3)
- **Fix:** `Makefile` (`venv`, `data`, `pipeline`, `seeds`, `plots`, `test`, `verify`, `all`) documents and
  automates the whole chain including the dataset download; `results/plots/attack_family_comparison.png`
  plots ASR per attack family per configuration; `tests/test_summarize.py` (11 tests) covers the aggregation,
  bootstrap CI and both table writers, plus a contract test on the committed `results/seed_42.json`
  (required keys, targeted attacks, zero integer violations for realisable attacks, adaptive + transferred
  attacks for every configuration). `scripts/audit_numbers.py` (+ `tests/test_docs_numbers.py`, `make audit`)
  fails the suite if any decimal in the README or slide outline cannot be found in `results/*.json`. `RealisabilityProjection.decode_numeric` (with a test) maps an attacked
  feature vector back to raw KDD field values so the realisability claim is checkable field by field.
- **Files:** `Makefile`, `src/evaluation/generate_visualizations.py`, `src/preprocessing/nsl_kdd.py`,
  `tests/test_summarize.py`, `tests/test_realisability.py`, `README.md`.
- **Verification:** `pytest` → **37 passed**; a from-scratch rebuild of the whole six-seed matrix in a fresh
  sandbox (new virtualenv, re-downloaded dataset, no cached checkpoints) reproduced every non-latency number
  of the previous run bitwise.

---

## 2. What I did **not** fix, and why

1. **Packet-level realism.** Perturbations are projected onto packet-realisable *feature* values (integers,
   bounded rates, one-hots) but are still not serialised into bytes on the wire; proving they survive a
   parser and can be emitted by a TCP/IP stack is out of scope. Explicit limitation, no longer implied.
2. **C&W subset size.** 600 samples (≈231 eligible) — 100 Adam steps per sample are the dominant cost.
   Intervals are still wide (94.62 ± 2.85%) and are reported with a bootstrap CI (§1.20) rather than as a
   tight estimate.
3. **Six seeds, no confidence intervals.** 42–47 give mean ± std but not tight CIs; the generator's variance
   (0–99.7%) shows how misleading a small-sample mean can be, which is why it is excluded from claims.
4. **The LSTM is still seed-sensitive** (test recall 40.47–78.13%). Clipping + 4 epochs removed divergence,
   not variance; fixing it properly would mean changing the architecture (e.g. a feature-embedding input
   instead of a 122-step scalar sequence), which would break comparability with the previous results.
5. **Adversarial training is ε-bounded only.** Under a minimum-distance attacker it provides ~1.5 points of
   ASR reduction (92.75% vs 94.62%), i.e. nothing. Making it robust to C&W would require much larger
   perturbation budgets in training, which destroys clean accuracy on this dataset; not attempted.
6. **Multi-class / other datasets.** The 5-class labels exist in the preprocessing output but the pipeline,
   UNSW-NB15 and CICIDS2017 preprocessors are untouched.
7. **Legacy artefacts.** The pre-fix checkpoints in `models_saved/*.pt` and
   `models_saved/baseline_metrics.json` are stale (old protocol, trained with leakage). Per the brief they
   were left in place; the pipeline no longer loads them — it uses per-seed checkpoints in
   `models_saved/seed_<seed>/` (gitignored).
8. **`src/models/train_baseline.py` standalone script** still does not seed itself; the pipeline no longer
   uses it (it calls `train_torch_model` directly with seeded loaders).
9. **Nothing was tuned to improve the numbers.** No hyper-parameter search, no re-runs to pick a favourable
   seed. The C&W hyper-parameters (lr 0.1, 100 steps, c = 10) were chosen by a single sweep on the *fast*
   smoke model to reach a comparable optimisation quality to ART — before that sweep the attack was
   under-optimised and reported 0–22% ASR; the sweep is documented in §1.15.

---

## 3. Metric changes at a glance (6-seed means)

| Quantity | Before (old protocol) | After (v1, mean ± std) |
| :--- | :---: | :---: |
| RF validation accuracy | 0.9990 (leaked) | 0.9978 ± 0.0002 |
| DNN validation accuracy | 0.9964 (leaked) | 0.9945 ± 0.0006 |
| DNN test accuracy | 0.7987 | 0.7923 ± 0.0131 |
| Undefended FGSM ε=0.05 | acc 0.5612, "ASR" 16.10% | acc 0.7651 ± 0.0162, ASR 9.18 ± 1.87%, FNR 38.73 ± 1.47% |
| Undefended FGSM ε=0.20 | acc 0.4820, "ASR" 16.45% | acc 0.7138 ± 0.0151, ASR 25.88 ± 2.75% |
| Undefended PGD ε=0.10 | acc 0.5256, "ASR" 8.12% | acc 0.7435 ± 0.0148, ASR 16.21 ± 1.80% |
| Undefended PGD ε=0.10, packet-realisable | — | acc 0.7453 ± 0.0156, ASR 15.40 ± 1.56%, 0 violations |
| Undefended C&W L2 | acc 0.4875, "ASR" 39.09% | ART 0.7103 ± 0.0866, in-loop 0.9975 ± 0.0060; realisable 0.9462 ± 0.0285 |
| Hybrid vs FGSM ε=0.20 | acc 0.7860, "ASR" 31.98% | acc 0.7451 ± 0.0133, adaptive ASR 17.80 ± 2.73%, transferred 6.47 ± 3.16% |
| Hybrid vs PGD ε=0.10 | acc 0.7956, "ASR" 30.06% | acc 0.7595 ± 0.0138, adaptive ASR 12.85 ± 2.88%, transferred 5.25 ± 1.11% |
| Hybrid vs realisable C&W | acc 0.5750, "ASR" 44.55% | acc 0.4508 ± 0.0269, adaptive ASR 94.31 ± 3.83% |
| Exploratory generator | 0.00% baseline / 100.00% defended | 98.48 / 8.12 / 99.68 / 26.31 / 0.00 / 0.00% undefended (per seed) |
| Latency (baseline DNN) | 0.3424 ms, 1,000,700 PPS (model-only) | 0.106 ms median (fast path) / 0.973 ms (sklearn path) end-to-end, 8,446 ± 1,285 samples/s |

---

## 4. Verification performed

1. **Clean checkout** of the branch (`git clone` into an empty directory, dataset copied in, no cached
   processed arrays or checkpoints) → `python -m pytest` green; `python run_pipeline.py --seed 42`
   completed end-to-end and wrote `results/seed_42.json`.
2. **Reproducibility:** after the round-2 attack changes, the six-seed rerun re-derived every metric of the
   previous run for seed 42 (same `n_eligible` = 984, same ASR, same clean metrics) once the cached
   checkpoints were reused, which confirms the pipeline is deterministic per seed and that the cache is
   correct.
3. **Fast smoke run** (`--seed 42 --fast`) writes only `results/seed_42_fast.json`, so smoke runs cannot
   overwrite reportable numbers; the file is deleted before committing.
4. **Six-seed matrix:** `python run_pipeline.py --seeds 42 43 44 45 46 47 --summarize` → `results/seed_*.json`,
   `summary.json`, `summary_tables.md`, `latex_tables.tex`; results JSON contains `attack_targeted`,
   `target_class`, `attack_source`, `realisable`, `eot_samples`, `in_loop_projection`,
   `integer_field_violations`, `n_eligible`/`n_flipped`, `random_noise_control` and the evaluation-subset
   indices.
5. **Plots** regenerated from the new JSON: `results/plots/*.png`, transferability heatmap included.
6. **Consistency check:** every number in `README.md` and `presentation_slide_deck_outline.md` was copied
   from `results/summary_tables.md` / `results/summary.json` / named per-seed keys.
7. **From-scratch rebuild (round 3):** fresh sandbox, new virtualenv, dataset re-downloaded, no cached
   processed arrays or checkpoints → `make seeds` reproduced every metric of the previous six-seed run
   (FGSM/PGD/realisable-PGD/defense numbers bitwise identical; only the C&W subset size and the
   machine-dependent latency entries changed, both by design), then `pytest` → **37 passed**.

### Runtime budget

Full pipeline (models trained from scratch) ≈ 4–9 minutes per seed on 2 vCPUs, i.e. ≈ 25 min for the
six-seed matrix; reruns with cached per-seed checkpoints ≈ 4 minutes per seed. Within the 30 min per-run
budget.
