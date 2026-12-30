# Capstone Project Review Presentation: Slide Deck Outline

**Project Title:** Adversarial Robustness of Deep Learning Models in Network Intrusion Detection Systems (NIDS)  
**Presenter:** Capstone Project Team  
**Focus:** 6-Step Methodology Pipeline, Adversarial Vulnerability, Adaptive Defense Evaluation, and End-to-End Feasibility

> All numbers below come from the methodology-v1 runs (`results/seed_{42,43,44}.json`, aggregated in
> `results/summary.json`). Values are mean ± std over three seeds unless a single run is named. If a
> number here disagrees with `results/summary_tables.md`, the JSON wins.

---

### Slide 1: Title & Overview
- **Title:** Adversarial Robustness of Deep Learning in Network Intrusion Detection
- **Subtitle:** Targeted Evasion Attacks, Adaptive Defense Evaluation, and End-to-End CPU Feasibility
- **Team Members & Supervisors:** [Names / Roll Numbers / Department]
- **Key Takeaway:** Targeted, traffic-constrained perturbations flip up to **27.02 ± 1.93%** of the attacks
  that the detector catches on clean input (FGSM ε=0.20) and up to **68.17 ± 10.90%** for C&W L2. The best
  defense we could verify under an **adaptive** attacker (multi-ε adversarial training + input
  quantisation) reduces that to **16.97 ± 3.41%** (FGSM ε=0.20) — a real but modest gain. Full-pipeline
  inference costs **1.6–1.7 ms per packet (~600 packets/s)** on a 2-vCPU sandbox.

---

### Slide 2: Problem Statement & Motivation
- **The Core Issue:** ML/DL models are increasingly deployed inside NIDS to protect critical infrastructure.
- **The Blindspot:** Deep networks are vulnerable to gradient-based evasion: small feature perturbations
  that make malicious traffic look benign.
- **Physical Traffic Constraints:** Perturbations must respect packet grammar; the 90 protocol/service/flag
  features are held immutable during our attacks.
- **Operational Reality:** A detector must run at line rate. We benchmark the whole per-packet path
  (transform → sanitizer → model) against a 50 ms budget and a 1,000 packets/s target.

---

### Slide 3: Technology Stack
- **Environment:** CPython 3.11, pinned dependencies (`requirements.txt`), CPU-only.
- **ML / DL core:** scikit-learn (Random Forest, preprocessing), PyTorch (DNN, 1D-CNN, LSTM).
- **Adversarial generation:** custom PyTorch targeted FGSM/PGD with in-loop constraint projection,
  IBM ART for targeted C&W L2, and a **gradient-based perturbation generator (exploratory, not a GAN)**.
- **Hardware target:** commodity x86 CPU, single-threaded inference measurement.

---

### Slide 4: Proposed 6-Step Execution Methodology
- *Visual:* [Pipeline Flowchart]
  1. **Step 1: Dataset preparation** — KDDTrain+ split into train/validation *before* fitting any
     transformer; KDDTest+ untouched as the disjoint test set.
  2. **Step 2: Baseline training** — RF, DNN, 1D-CNN, LSTM trained on the train portion only.
  3. **Step 3: Targeted attack generation** — FGSM, PGD, C&W toward the Normal class, with the immutable
     feature mask applied inside the optimisation loop.
  4. **Step 4: Robustness evaluation** — conditional ASR (eligible set = attacks detected on clean input),
     legacy FNR reported separately.
  5. **Step 5: Defense evaluation** — every defense attacked **fresh, adaptively** (BPDA through the
     quantiser) and also with attacks transferred from the undefended model.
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

---

### Slide 6: Step 2 — Baseline Models & Clean Parity
- *Figure:* `results/plots/baseline_models_comparison.png`
- **Validation split (never trained on):**
  - Random Forest **99.78 ± 0.01%**
  - DNN **99.46 ± 0.08%**
  - 1D-CNN 98.56 ± 0.38%, LSTM 86.77 ± 6.55% (unstable across seeds)
- **Disjoint `KDDTest+`:** RF 77.71 ± 0.61% | DNN **79.16 ± 0.37%** | CNN 72.57 ± 1.41% | LSTM 76.86 ± 4.73%.
- *Context:* the 78–80% test accuracy reflects novel attack classes and concept drift in NSL-KDD; the ~99.5%
  validation figure is the "clean parity" number, and it is now genuinely held out.

---

### Slide 7: Steps 3 & 4 — Targeted Attacks & Vulnerability
- *Figure:* `results/plots/accuracy_vs_epsilon.png`
- **Undefended DNN, targeted toward Normal (conditional ASR):**
  - FGSM ε=0.01 → 4.07 ± 0.97% | ε=0.05 → 10.34 ± 0.69% | ε=0.10 → 14.86 ± 0.90% | ε=0.20 → **27.02 ± 1.93%**
  - PGD ε=0.10 (10 steps) → **15.57 ± 1.33%**
  - C&W L2 (200-sample subset) → **68.17 ± 10.90%**
- **Control:** Gaussian noise at σ=0.05 / 0.10 flips only 1.50 ± 0.40% / 1.99 ± 0.41% → the gradient attack is
  doing real work, not just perturbing features.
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
  - FGSM ε=0.05: 10.34% → **8.10 ± 2.69%**
  - FGSM ε=0.20: 27.02% → **16.97 ± 3.41%**
  - PGD ε=0.10: 15.57% → **12.73 ± 4.05%**
  - C&W L2: 68.17% → **20.88 ± 4.02%**
- **The trap:** the same hybrid looks far better under *transferred* attacks (3.73% / 6.61% / 5.32%). That
  gap is gradient masking, and it is what the previous version of this project reported as success.
- Quantisation alone and temperature scaling alone change **nothing** adaptively (10.62% / 15.97% ≈ baseline).
- Clean accuracy on the same subset: 79.17 ± 1.10% (undefended) vs 80.76 ± 1.70% (hybrid).

---

### Slide 11: Step 6 — End-to-End Feasibility (CPU)
- *Figure:* `results/plots/realtime_feasibility_benchmark.png`
- **Per-packet path** (scaler + one-hot + optional sanitizer + model forward), 50 warm-up + 1000 timed runs,
  `torch.set_num_threads(1)`:
  - Baseline DNN: median **1.61 ms**, p95 **2.10 ms**, ~**647 samples/s**
  - Hybrid: median **1.73 ms**, p95 **2.27 ms**, ~**602 samples/s**
- **Verdict:** the 50 ms latency budget is met with a wide margin; the 1,000 pps target is **not** met on a
  2-vCPU sandbox. The scikit-learn transform dominates; the model forward pass is a small fraction.
- The earlier "700k–1M PPS" claims timed only batched model forward passes and are withdrawn.

---

### Slide 12: Conclusion & Future Scope
- **Conclusions:**
  - Targeted, constraint-respecting attacks evade a meaningful share of detected traffic; C&W is strongest.
  - Only adversarial training (alone or in the hybrid) reduces **adaptive** ASR, by ~15–40% relative.
  - Quantisation, temperature scaling and distillation provide no adaptive robustness — they only look good
    against transferred attacks.
  - End-to-end latency is dominated by per-packet preprocessing, not by the model.
- **Future Scope:**
  - Prove packet-level feasibility (map perturbations back to real packet fields / PCAP replay).
  - Extend to multi-class detection and to UNSW-NB15 / CICIDS2017.
  - Vectorised or precompiled preprocessing to reach line-rate throughput.
  - Stronger adaptive attacks (EOT over quantisation, margin-based C&W) and more seeds.
- **Q&A:** Thank You!
