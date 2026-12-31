# Capstone Project Review Presentation: Slide Deck Outline

**Project Title:** Adversarial Robustness of Deep Learning Models in Network Intrusion Detection Systems (NIDS)  
**Presenter:** Capstone Project Team  
**Focus:** 6-Step Methodology Pipeline, Adversarial Vulnerability, Adaptive Defense Evaluation, and End-to-End Feasibility

> All numbers below come from the methodology-v1 runs (`results/seed_{42..47}.json`, aggregated in
> `results/summary.json`). Values are mean ± std over six seeds unless a single run is named; the
> summary JSON also carries a 95 % bootstrap CI of every mean. If a number here disagrees with
> `results/summary_tables.md`, the JSON wins.

---

### Slide 1: Title & Overview
- **Title:** Adversarial Robustness of Deep Learning in Network Intrusion Detection
- **Subtitle:** Targeted Evasion Attacks, Adaptive Defense Evaluation, and End-to-End CPU Feasibility
- **Team Members & Supervisors:** [Names / Roll Numbers / Department]
- **Key Takeaway:** Targeted, traffic-constrained perturbations flip up to **25.88 ± 2.75%** of the attacks
  that the detector catches on clean input (FGSM ε=0.20) and up to **99.75 ± 0.60%** for an in-loop C&W L2 —
  **94.62 ± 2.85%** when the perturbation is forced to stay packet-realisable (integer counts, bounded
  rates). The best defense we could verify under an **adaptive** attacker (multi-ε adversarial training +
  input quantisation) reduces the ε-bounded ASR to **17.80 ± 2.73%** (FGSM ε=0.20) and **12.85 ± 2.88%**
  (PGD ε=0.10) — a real but modest gain that vanishes under the minimum-distance attacker (94.31 ± 3.83%).
  End-to-end inference costs **0.11–0.12 ms per packet (≈7,500–8,400 packets/s)** on the vectorised path.

---

### Slide 2: Problem Statement & Motivation
- **The Core Issue:** ML/DL models are increasingly deployed inside NIDS to protect critical infrastructure.
- **The Blindspot:** Deep networks are vulnerable to gradient-based evasion: small feature perturbations
  that make malicious traffic look benign.
- **Physical Traffic Constraints:** Perturbations must respect packet grammar: the 90 protocol/service/flag
  features are held immutable, and the realisable attack variants keep counters integral and rates in range.
- **Operational Reality:** A detector must run at line rate. We benchmark the whole per-packet path
  (transform → sanitizer → model) against a 50 ms budget and a 1,000 packets/s target.

---

### Slide 3: Technology Stack
- **Environment:** CPython 3.11, pinned dependencies (`requirements.txt`), CPU-only.
- **ML / DL core:** scikit-learn (Random Forest, preprocessing), PyTorch (DNN, 1D-CNN, LSTM).
- **Adversarial generation:** custom PyTorch targeted FGSM/PGD with in-loop constraint *and* packet-
  realisability projection (plus an EOT variant), a targeted in-loop C&W L2, IBM ART C&W kept for comparison,
  and a **gradient-based perturbation generator (exploratory, not a GAN)**.
- **Hardware target:** commodity x86 CPU, single-threaded inference measurement.

---

### Slide 4: Proposed 6-Step Execution Methodology
- *Visual:* [Pipeline Flowchart]
  1. **Step 1: Dataset preparation** — KDDTrain+ split into train/validation *before* fitting any
     transformer; KDDTest+ untouched as the disjoint test set.
  2. **Step 2: Baseline training** — RF, DNN, 1D-CNN, LSTM trained on the train portion only.
  3. **Step 3: Targeted attack generation** — FGSM, PGD, realisable PGD, EOT-PGD and in-loop C&W toward the
     Normal class, with the feature mask (and packet-type constraints) applied inside the optimisation loop.
  4. **Step 4: Robustness evaluation** — conditional ASR (eligible set = attacks detected on clean input),
     legacy FNR reported separately.
  5. **Step 5: Defense evaluation** — every defense attacked **fresh, adaptively** (BPDA + EOT through the
     quantiser, plus an unbounded C&W) and also with attacks transferred from the undefended model.
  6. **Step 6: End-to-end feasibility** — preprocessing → sanitizer → model, median/p95 latency and honest
     throughput.

---

### Slide 5: Step 1 — Leakage-Free Split & Traffic Masks
- **Partitions:** 107,077 train / 18,896 validation / 22,544 test (`KDDTest+`).
- **Leakage control:** `OneHotEncoder` and `MinMaxScaler` are fitted on the train portion only; validation
  and test rows are transformed with the frozen objects and clipped to `[0, 1]`.
- **Fixed 122-dimensional schema:** 38 scaled numeric features + 84 one-hot protocol/service/flag columns,
  declared explicitly so the feature space does not depend on the split.
- **Constraint mask:** 32 mutable statistical features, 90 immutable functional features. Constrained PGD
  keeps the immutable features **bitwise** identical to clean input (unit-tested).
- **Packet realisability:** 17 of the mutable features are integer counters and 15 are rates/ratios; the
  `realisable_*` attacks round counters in raw units and clip rates, leaving **0** integer-field violations
  (unconstrained FGSM/PGD leave 10–15k).

---

### Slide 6: Step 2 — Baseline Models & Clean Parity
- *Figure:* `results/plots/baseline_models_comparison.png`
- **Validation split (never trained on):**
  - Random Forest **99.78 ± 0.02%**
  - DNN **99.45 ± 0.06%**
  - 1D-CNN 98.58 ± 0.31%, LSTM 92.78 ± 4.28% (still seed-sensitive)
- **Disjoint `KDDTest+`:** RF 77.80 ± 1.05% | DNN **79.23 ± 1.31%** | CNN 73.13 ± 1.50% | LSTM 76.74 ± 6.12%.
- *Context:* the 78–80% test accuracy reflects novel attack classes and concept drift in NSL-KDD; the ~99.5%
  validation figure is the "clean parity" number, and it is now genuinely held out.

---

### Slide 7: Steps 3 & 4 — Targeted Attacks & Vulnerability
- *Figure:* `results/plots/accuracy_vs_epsilon.png`
- **Undefended DNN, targeted toward Normal (conditional ASR):**
  - FGSM ε=0.01 → 3.53 ± 0.87% | ε=0.05 → 9.18 ± 1.87% | ε=0.10 → 14.44 ± 2.19% | ε=0.20 → **25.88 ± 2.75%**
  - PGD ε=0.10 (10 steps) → **16.21 ± 1.80%**; packet-realisable PGD ε=0.10 → **15.40 ± 1.56%**
  - C&W L2 in-loop (600-sample subset) → **99.75 ± 0.60%**; realisable → **94.62 ± 2.85%**
- **Control:** Gaussian noise at σ=0.05 / 0.10 flips only 1.37 ± 0.46% / 1.68 ± 0.44% → the gradient attack is
  doing real work, not just perturbing features (6.7–8.6× more effective).
- **Caveat:** the old "accuracy collapse to 48%" figures came from *untargeted* attacks that break benign
  traffic too; targeted evasion is harder and gives smaller accuracy drops.

---

### Slide 8: Cross-Model Transferability
- *Figure:* `results/plots/transferability_heatmap.png`
- Attacks crafted on the DNN transfer to other architectures. Example (seed 42): Random Forest accuracy on
  the adversarial subset falls from **78.52%** to **70.00%** under FGSM ε=0.20 (`results/seed_42.json →
  transferability`).
- The LSTM's numbers barely move: its 122-step, single-channel encoding washes out early-timestep
  perturbations. That is an encoding artefact, **not** robustness — see README "Failure Analysis".
- *Implication:* black-box attackers need no knowledge of the deployed model family.

---

### Slide 9: Step 5 — Defense Stack Under Test
- **Layer 1 — Input quantisation** of mutable features to a 0.05 grid, attacked with a straight-through
  estimator (BPDA) so quantisation cannot hide behind a zero gradient.
- **Layer 2 — Multi-ε adversarial training:** 12k clean + FGSM ε=0.01 + FGSM ε=0.05 + PGD ε=0.10, all
  generated from the **train** split; clean and adversarial halves sanitised identically.
- **Calibration — temperature scaling**, fitted on the validation split (converges to T = 1.0; it is *not*
  distillation and provides no robustness).
- **Separate option — true teacher→student distillation** (`src/defenses/distillation.py`).

---

### Slide 10: Defense Performance (Adaptive vs Transferred)
- *Figure:* `results/plots/attack_recovery_comparison.png`
- **Adaptive ASR, hybrid (AT + sanitizer + T):**
  - FGSM ε=0.05: 9.18% → **7.48 ± 1.97%**
  - FGSM ε=0.20: 25.88% → **17.80 ± 2.73%**
  - PGD ε=0.10: 16.21% → **12.85 ± 2.88%** (EOT variant 12.75 ± 2.89%)
  - Realisable in-loop C&W: 94.62% → **94.31 ± 3.83%** — no gain outside the ε-ball
- **The trap:** the same hybrid looks far better under *transferred* attacks (3.45% / 6.47% / 5.25%). That
  gap is gradient masking, and it is what the previous version of this project reported as success.
- Quantisation alone and temperature scaling alone change **nothing** adaptively (9.44% / 16.21% ≈ baseline).
- Clean accuracy on the same subset: 79.23 ± 1.31% (undefended) vs 80.45 ± 1.43% (hybrid).

---

### Slide 11: Step 6 — End-to-End Feasibility (CPU)
- *Figure:* `results/plots/realtime_feasibility_benchmark.png`
- **Per-packet path** (scaler + one-hot + optional sanitizer + model forward), 50 warm-up + 1000 timed runs,
  `torch.set_num_threads(1)`:
  - Baseline DNN, scikit-learn transform: median **0.973 ms**, p95 1.305 ms, ~**994 samples/s**
  - Baseline DNN, **vectorised fast path**: median **0.106 ms**, p95 0.180 ms, **8,446 ± 1,285 samples/s**
  - Hybrid, vectorised fast path: median **0.124 ms**, p95 0.187 ms, **7,497 ± 907 samples/s**
- **Verdict:** the 50 ms budget is met with two orders of magnitude to spare, and the 1,000 pps target is met
  on the fast path (7.5–8.4×) and only borderline (≈1×) on the scikit-learn path. Latency is
  machine-dependent; an earlier sandbox measured 0.18 ms / 5,228 samples/s for the same fast path.
- The earlier "700k–1M PPS" claims timed only batched model forward passes and are withdrawn.

---

### Slide 12: Conclusion & Future Scope
- **Conclusions:**
  - Targeted, constraint-respecting attacks evade a meaningful share of detected traffic; an in-loop C&W
    evades essentially all of it (99.75%; 94.62% packet-realisable).
  - Only adversarial training (alone or in the hybrid) reduces **adaptive** ASR, by ~19–31% relative and only
    inside the ε-ball it was trained on; under the minimum-distance attacker every defense is at 90–99%.
  - Quantisation, temperature scaling and distillation provide no adaptive robustness — they only look good
    against transferred attacks.
  - End-to-end latency is dominated by per-packet preprocessing, not by the model (0.18 ms once vectorised).
- **Future Scope:**
  - Prove packet-level feasibility (map perturbations back to real packet fields / PCAP replay).
  - Extend to multi-class detection and to UNSW-NB15 / CICIDS2017.
  - Wire-level (PCAP) realisation of the packet-realisable perturbations.
  - Architecture change for the LSTM (feature embedding instead of a 122-step scalar sequence) to remove its
    seed sensitivity; more seeds and bootstrap confidence intervals on the C&W subset.
- **Q&A:** Thank You!
