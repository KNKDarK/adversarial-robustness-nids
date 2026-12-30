# Improvement Report — methodology fixes (`improve/v1`)

Scope: the adversarial-robustness NIDS project (NSL-KDD, PyTorch + scikit-learn + IBM ART).
Every value below was produced by an executed run of this repository:

- **before** values: the committed pre-fix results file (`results/capstone_pipeline_results.json` at
  commit `d24df9b`).
- **after** values: `results/seed_{42,43,44}.json` aggregated by `src/evaluation/summarize_results.py`
  into `results/summary.json` (mean ± std over 3 seeds), produced by `run_pipeline.py --seeds 42 43 44
  --summarize`.

One deviation from the original brief: the work is on the session branch
`arena/d711dd37-adversarial-robustness-nids` (branch creation is fixed by the environment), with the three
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
- **Before → after:** RF "holdout" accuracy 0.9990 → validation-split accuracy **0.9978 ± 0.0001**;
  DNN 0.9964 → **0.9946 ± 0.0008**. Test accuracy is unchanged in nature (RF 0.7734 → 0.7771 ± 0.0061;
  DNN 0.7987 → 0.7916 ± 0.0037), which is expected: KDDTest+ was always disjoint.

### 1.2 No seed control
- **Bug:** only `train_test_split(random_state=42)` and the RF were seeded; weight initialisation,
  DataLoader shuffling, adversarial-training shuffles, PGD random starts and the evaluation subset were not.
- **Fix:** `src/utils/seeding.py::set_seed` (Python/NumPy/PyTorch/CUDA, cuDNN deterministic) called at
  entry and before each model fit; seeded `torch.Generator` for every shuffling DataLoader; seeded PGD
  random start, noise control and evaluation subset.
- **Files:** `src/utils/seeding.py` (new), `run_pipeline.py`, `src/attacks/generate_attacks.py`,
  `src/defenses/hybrid_defense.py`.
- **Verification:** `tests/test_seeds.py`; plus a re-run of seed 42 in a different working directory
  reproduced `results/seed_42.json` with **0 differences** outside timestamps and latency (§4).

### 1.3 "ASR" was really FNR
- **Bug:** `compute_metrics` defined ASR = fraction of *all* attack samples predicted Normal. Attacks that
  the detector already missed counted as attack successes.
- **Fix:** ASR is now conditional on the **eligible** set (attack samples detected on clean input):
  `asr = n_flipped / n_eligible`, reported together with `n_eligible`, `n_flipped`, `clean_recall`,
  `robust_recall`, `fpr_clean`, `fpr_adv`. The old unconditional metric is kept as `fnr` /
  `evasion_rate_percent`.
- **Files:** `src/evaluation/evaluate_pipeline.py`.
- **Before → after (FGSM ε=0.05):** old "ASR" 16.10% (a single unconditional number) → ASR 10.34 ± 0.69%
  with FNR 39.22 ± 1.15% reported separately. The two definitions are not interchangeable; both are now
  in the JSON, and the README defines them.

### 1.4 Attacks were untargeted (`y=None`)
- **Bug:** FGSM/PGD maximised classification error; the paper/tables implied evasion of malicious traffic.
- **Fix:** all attacks are targeted at the Normal class (`attack_targeted: true`, `target_class: 0`).
  C&W uses ART with a one-hot Normal target; FGSM/PGD are custom PyTorch implementations of the targeted
  loss (and are what the in-loop projection needed, see 1.5).
- **Files:** `src/attacks/generate_attacks.py`, `run_pipeline.py`.
- **Before → after (undefended DNN):** FGSM ε=0.20 accuracy 48.20% (untargeted, also destroys benign
  traffic) → 71.13 ± 0.73% with ASR 27.02 ± 1.93%. PGD ε=0.10: 52.56% → 74.33 ± 1.55%, ASR 15.57 ± 1.33%.
  The accuracy-drop numbers got "better" because the attack now pursues the correct objective; the evasion
  numbers are the comparable quantity.

### 1.5 Post-hoc constraint projection
- **Bug:** `apply_traffic_constraints` was applied *after* ART generated the perturbation, so the
  optimisation never respected the mask/box/ε-ball.
- **Fix:** for PGD the projection (box → ε-ball → immutable-restore) happens inside every iteration; FGSM
  projects its single step. `apply_traffic_constraints` remains as a helper for C&W (documented).
- **Files:** `src/attacks/generate_attacks.py`.
- **Verification:** `tests/test_masking.py` asserts bitwise-identical immutable features, `[0, 1]` bounds and
  the ε-ball after constrained PGD/FGSM.
- **Note:** the effect cannot be isolated in a single before/after number because targeting changed in the
  same commit; the constraint is now provable by test instead of by assertion.

### 1.6 Non-adaptive defense evaluation (gradient masking sold as robustness)
- **Bug:** attacks were generated once against the undefended DNN and then evaluated on the sanitised /
  adversarially trained model. The 0.05 quantiser also produces zero gradients, so white-box attacks broke.
- **Fix:** every defense configuration is attacked **fresh** (`attack_source: "adaptive_on_defense"`) *and*
  with the undefended-model attacks (`attack_source: "undefended"`). The sanitizer exposes a
  straight-through estimator (BPDA) so gradients flow through rounding.
- **Files:** `src/defenses/hybrid_defense.py`, `run_pipeline.py`.
- **Before → after:** old "defended" accuracy at FGSM ε=0.20 was 78.60% (blocked-gradient evaluation).
  Adaptive hybrid: accuracy 75.03 ± 1.66%, ASR **16.97 ± 3.41%** vs transferred ASR 6.61 ± 2.91%. The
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
  DNN in all three seeds (1.5 for one hybrid run), adaptive ASR identical to the undefended model
  (15.57 ± 1.33% at PGD ε=0.10). Real distillation: 15.87 ± 3.89% — no improvement.

### 1.8 "IDS-GAN" is a generator without a discriminator, and its reported reversal was an artefact
- **Bug:** the module advertised a GAN and reported ASR 0.00% (baseline) vs 100.00% (defended), i.e. the
  attack worked only against the defended model.
- **Fix:** renamed to gradient-based perturbation generator, results key `gradient_generator_exploratory`,
  excluded from all robustness conclusions, and documented in the README "Failure Analysis".
- **Files:** `src/attacks/generate_attacks.py`, `run_pipeline.py`, `README.md`.
- **Before → after (per seed, undefended / hybrid):** 0.00% / 100.00% → 98.48% / 0.00% (seed 42),
  8.12% / 55.20% (seed 43), 99.68% / 19.75% (seed 44). The reversal is seed-dependent optimisation noise,
  not a defense property, and is now reported as such.

### 1.9 Single-epsilon adversarial training
- **Bug:** AT used one FGSM ε=0.05 batch; the sanitizer was applied to the adversarial half only.
- **Fix:** `ADVERSARIAL_TRAINING_EPSILONS = [0.01, 0.05, 0.10]` (FGSM, FGSM, PGD) generated from the train
  split; hybrid AT sanitises clean and adversarial halves identically; an unsanitised AT model is kept as
  its own configuration so train/test distributions match in both cases.
- **Files:** `run_pipeline.py`, `src/defenses/hybrid_defense.py`.
- **Before → after:** old defended accuracy plateau ~78.6–80.4% at all ε → adaptive ASR 3.30% (ε=0.01) →
  17.68% (ε=0.20), degrading monotonically as it should.

### 1.10 Misleading latency / throughput
- **Bug:** only a batched model forward pass was timed, then divided to report 705,168 / 1,000,700 PPS.
- **Fix:** `benchmark_end_to_end_latency` times scaler + one-hot + (sanitizer) + model per packet,
  50 warm-up runs, 1000 measured runs, `torch.set_num_threads(1)`, median/p95 and true throughput.
- **Files:** `src/evaluation/evaluate_pipeline.py`, `run_pipeline.py`.
- **Before → after:** 0.3450 ms / 705,168 PPS → median **1.61 ms**, p95 **2.10 ms**, **647 samples/s**
  (baseline DNN); hybrid 1.73 ms / 2.27 ms / 602 samples/s. The 50 ms budget is met; the 1,000 pps target is
  **not** met and is now reported as a failure.

### 1.11 Biased evaluation subset
- **Bug:** `X_test[:2500]` took the first 2500 rows of KDDTest+, which are ordered by attack family.
- **Fix:** seeded `rng.choice` sample of 2500 rows; indices stored in `evaluation_subset.indices`.
- **Files:** `run_pipeline.py`.
- **Effect:** malicious fraction of the subset is now ~55–57% instead of the biased slice; eligible counts
  (`n_eligible` ≈ 952) are reported with every ASR.

### 1.12 No random-noise control
- **Fix:** Gaussian noise control on the mutable features at σ = 0.05 / 0.10, stored under
  `random_noise_control` (undefended and hybrid).
- **Effect:** noise flips 1.50 ± 0.40% / 1.99 ± 0.41% of eligible attacks vs 10.34 ± 0.69% / 14.86 ± 0.90%
  for FGSM at the same magnitude — the attacks are not generic perturbation.

### 1.13 No multi-seed reporting, tests, CI, license, pinned deps
- **Fix:** `results/seed_{42,43,44}.json` + `results/summary.json` (mean ± std) + generated Markdown/LaTeX
  tables; `tests/` (16 tests) + `pytest.ini`; `.github/workflows/tests.yml`; MIT `LICENSE`; pinned
  `requirements.txt` with the unused `tensorflow`, `foolbox`, `torchvision`, `tqdm` removed (verified by
  grep that nothing imports them); the non-existent "PyTorch 2.15" badge replaced by 2.5.1 and the MIT
  badge re-added after adding the license.
- **Files:** see commit `chore: seeds matrix, tests, license, pinned deps`.
- **Verification:** `pytest` → 16 passed (local and in a clean checkout).

### 1.14 Documentation that contradicted the code
Full rewrite of `README.md` (scope/limitations, methodology, generated tables, failure analysis,
reproducibility) and of `presentation_slide_deck_outline.md`. Claims corrected:

| Old claim | Corrected wording |
| :--- | :--- |
| "99.9% holdout validation accuracy" | 99.78 ± 0.01% on a genuinely held-out validation split (models never trained on it) |
| "ASR" = evasion over all attacks | ASR is conditional on clean-detected attacks; the unconditional number is `fnr` |
| "Hybrid defense restores accuracy to 80%+ (+30.4%)" | Hybrid lowers **adaptive** ASR from 27.02% to 16.97% at FGSM ε=0.20 (≈37% relative) |
| "Gradient masking / defensive distillation T=5.0" | Temperature scaling is calibration (fitted T=1.0); it changes no prediction and adds no robustness |
| "IDS-GAN" | Gradient-based perturbation generator (exploratory, no discriminator), excluded from conclusions |
| "0.34 ms, 700k–1M PPS, 146×/1000× above target" | 1.61 ms median / 2.10 ms p95 / ~647 samples/s end-to-end; 1 kpps target **not met** |
| "FGSM drops accuracy by 31.7%" | Untargeted attack; targeted evasion yields ASR 27.02% at ε=0.20 and accuracy 71.13% |
| "Transfer to RF drops accuracy to 47.2%" | RF 78.52% → 70.00% at FGSM ε=0.20 (seed 42, `transferability`) |
| "PyTorch 2.15" badge | PyTorch 2.5.1 |
| "Multi-dataset ingestion (NSL-KDD, UNSW-NB15, CICIDS2017)" | The pipeline evaluates NSL-KDD only; the other preprocessors are unused |
| Attacks "respect packet grammar / are unroutable if they violate constraints" | Perturbations respect a feature-level constraint set; packet-level feasibility is **not** shown |

---

## 2. What I did **not** fix, and why

1. **Packet-level realism.** Perturbations are still feature-space vectors. Mapping them back to real packet
   fields (and proving they survive a parser) is a research task beyond this fix; it is now an explicit
   limitation instead of an implied claim.
2. **C&W remains ART-based and post-hoc projected**, on a 200-sample subset. Only FGSM/PGD got in-loop
   projection. Its eligible set is ~80 samples, so C&W ASR has a wide interval (68.17 ± 10.90% undefended,
   20.88 ± 4.02% hybrid). A fully in-loop C&W would need a custom optimiser; not attempted under the runtime
   budget.
3. **Only three seeds.** Enough for mean ± std, not enough for tight confidence intervals on the small C&W
   subset. No bootstrap CIs were added.
4. **The LSTM's behaviour was not fixed.** Its feature-as-sequence encoding makes it nearly insensitive to
   early-timestep perturbations and unstable in training (validation accuracy 86.77 ± 6.55%, FPR up to
   32.7% in one seed). The architecture was kept for comparability; the artefact is documented instead of
   hidden.
5. **Throughput target not met.** ~2 ms/packet on a 2-vCPU sandbox vs a 1,000 pps target. Optimising the
   per-packet scikit-learn transform was out of scope; the number is reported honestly as a failure rather
   than improved by changing the measurement.
6. **No EOT over the quantiser.** Only BPDA (straight-through). Expectation-over-transformation would be a
   stronger adaptive attack.
7. **Multi-class / other datasets.** The 5-class labels exist in the preprocessing output but the pipeline,
   UNSW-NB15 and CICIDS2017 preprocessors are untouched.
8. **Legacy artefacts.** The pre-fix checkpoints in `models_saved/*.pt` and `models_saved/baseline_metrics.json`
   are stale (old protocol, trained with leakage). Per the brief ("do not touch committed model
   checkpoints") they were left in place; the pipeline no longer loads them — it uses per-seed checkpoints in
   `models_saved/seed_<seed>/` (gitignored). Delete them if you want a clean tree.
9. **`src/models/train_baseline.py` standalone script** still does not seed itself; the pipeline no longer
   uses it (it calls `train_torch_model` directly with seeded loaders).
10. **Nothing was tuned to improve the numbers.** No hyper-parameter search, no re-runs to pick a favourable
    seed. Epochs were chosen for the ~30 min CPU budget (DNN 8, CNN 6, LSTM 2; full run ≈ 9 min per seed).

---

## 3. Metric changes at a glance (3-seed means)

| Quantity | Before (old protocol) | After (v1, mean ± std) |
| :--- | :---: | :---: |
| RF validation accuracy | 0.9990 (leaked) | 0.9978 ± 0.0001 |
| DNN validation accuracy | 0.9964 (leaked) | 0.9946 ± 0.0008 |
| DNN test accuracy | 0.7987 | 0.7916 ± 0.0037 |
| Undefended FGSM ε=0.05 | acc 0.5612, "ASR" 16.10% | acc 0.7592 ± 0.0142, ASR 10.34 ± 0.69%, FNR 39.22 ± 1.15% |
| Undefended FGSM ε=0.20 | acc 0.4820, "ASR" 16.45% | acc 0.7113 ± 0.0073, ASR 27.02 ± 1.93% |
| Undefended PGD ε=0.10 | acc 0.5256, "ASR" 8.12% | acc 0.7433 ± 0.0155, ASR 15.57 ± 1.33% |
| Undefended C&W L2 | acc 0.4875, "ASR" 39.09% | acc 0.5467 ± 0.0501, ASR 68.17 ± 10.90% |
| Hybrid vs FGSM ε=0.20 | acc 0.7860, "ASR" 31.98% | acc 0.7503 ± 0.0166, adaptive ASR 16.97 ± 3.41% |
| Hybrid vs PGD ε=0.10 | acc 0.7956, "ASR" 30.06% | acc 0.7609 ± 0.0185, adaptive ASR 12.73 ± 4.05% |
| Hybrid vs C&W L2 | acc 0.5750, "ASR" 44.55% | acc 0.7383 ± 0.0325, adaptive ASR 20.88 ± 4.02% |
| Exploratory generator | 0.00% baseline / 100.00% defended | 98.48 / 8.12 / 99.68% undefended, 0.00 / 55.20 / 19.75% hybrid (per seed) |
| Latency | 0.3424 ms, 1,000,700 PPS (model-only) | 1.61 ms median / 2.10 ms p95 / 647 samples/s (end-to-end) |

---

## 4. Verification performed

1. **Clean checkout** of the branch (`git clone` into an empty directory, dataset copied in, no cached
   processed arrays or checkpoints) → `python -m pytest` → **16 passed**; `python run_pipeline.py --seed 42`
   completed end-to-end and wrote `results/seed_42.json` (≈9 min on 2 CPU cores).
2. **Reproducibility:** the clean-checkout run reproduced the committed `results/seed_42.json` with
   **0 differences** in every field except `meta.created_utc` and the latency block (wall-clock dependent).
3. **Final commit** re-verified: `pytest` 16 passed; `python run_pipeline.py --seed 42 --fast` writes only
   `results/seed_42_fast.json`, so smoke runs cannot overwrite reportable numbers.
4. **Three-seed matrix:** `python run_pipeline.py --seeds 42 43 44 --summarize` → `results/seed_43.json`,
   `seed_44.json`, `summary.json`; results JSON contains `attack_targeted`, `target_class`,
   `attack_source`, `n_eligible`/`n_flipped`, `random_noise_control`, and the evaluation-subset indices.
5. **Plots** regenerated from the new JSON: `results/plots/*.png`, transferability heatmap included.
6. **Consistency check:** every number in `README.md` and `presentation_slide_deck_outline.md` was copied
   from `results/summary_tables.md` / `results/summary.json` / named per-seed keys.

### Runtime budget

Full pipeline ≈ 9 minutes per seed on 2 vCPUs (baseline training ≈ 4 min, defenses ≈ 1 min, attacks and
adaptive evaluation ≈ 2.5 min, latency benchmark ≈ 1 min), i.e. ≈ 27 min for the three-seed matrix —
within the 30 min per-run budget.
