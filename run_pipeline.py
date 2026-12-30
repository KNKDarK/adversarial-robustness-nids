"""
Master Orchestration Pipeline (methodology v1)

Steps:
1. Dataset preparation: KDDTrain+ -> train/validation split BEFORE fitting the
   encoder/scaler (no validation leakage), KDDTest+ kept as the disjoint test set.
2. Baseline training (RF, DNN, 1D-CNN, LSTM) on the train portion only; clean
   metrics reported on the validation split AND on the disjoint test set.
3. Targeted attack generation (FGSM, PGD, C&W toward the Normal class) with
   in-loop traffic-constraint projection, plus a random-noise control and an
   exploratory gradient-based generator.
4. Robustness evaluation with the corrected conditional ASR definition.
5. Defense evaluation: every defense configuration is attacked FRESH (adaptive
   white-box attacks, BPDA through the input sanitizer). Attacks generated against
   the undefended model are also reported to expose gradient-masking illusions.
6. Honest end-to-end latency / throughput benchmark on CPU.

All randomness is derived from `--seed`. Results are written to
results/seed_<seed>.json (seed 42 is also mirrored to
results/capstone_pipeline_results.json for backwards compatibility).

Usage:
    python run_pipeline.py --seed 42
    python run_pipeline.py --seeds 42 43 44 --summarize
"""

import argparse
import datetime
import json
import os
import sys

import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Project root on sys.path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.utils.seeding import set_seed, torch_generator
from src.preprocessing.nsl_kdd import preprocess_nsl_kdd, load_processed, PREPROCESSING_PROTOCOL
from src.models.architectures import get_random_forest, DNNModel, CNN1DModel, LSTMModel
from src.models.train_baseline import train_torch_model
from src.attacks.generate_attacks import (
    get_art_pytorch_classifier,
    generate_fgsm_attacks,
    generate_pgd_attacks,
    generate_cw_attacks,
    generate_random_noise_control,
    train_and_generate_gradient_generator,
    TARGET_CLASS_NORMAL,
)
from src.defenses.hybrid_defense import (
    DefensiveInputSanitizer,
    TemperatureScaledModel,
    train_adversarial_hybrid,
)
from src.defenses.distillation import train_distilled_student
from src.evaluation.evaluate_pipeline import (
    compute_metrics,
    compute_evasion_metrics,
    benchmark_end_to_end_latency,
)

# ---------------------------------------------------------------------------
# Experiment configuration (single source of truth; also written to results JSON)
# ---------------------------------------------------------------------------
SEED = 42
PROTOCOL_VERSION = "improve/v1"
VAL_SIZE = 0.15
EVAL_SUBSET_SIZE = 2500
FGSM_EPSILONS = [0.01, 0.05, 0.10, 0.20]
PGD_EPSILONS = [0.05, 0.10]
PGD_STEPS = 10
NOISE_EPSILONS = [0.05, 0.10]
CW_SAMPLE_SIZE = 200
CW_MAX_ITER = 10
GENERATOR_EPOCHS = 8
ADVERSARIAL_TRAINING_EPSILONS = [0.01, 0.05, 0.10]
ADV_TRAIN_SIZE = 12000
SANITIZER_STEP = 0.05
EPOCHS_DNN = 8
EPOCHS_CNN = 6
EPOCHS_LSTM = 2
DISTILL_EPOCHS = 6
LATENCY_WARMUP = 50
LATENCY_RUNS = 1000

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw", "nsl_kdd")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed", "nsl_kdd")
MODELS_DIR = os.path.join(BASE_DIR, "models_saved")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def config_dict() -> dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "preprocessing_protocol": PREPROCESSING_PROTOCOL,
        "validation_split_fraction": VAL_SIZE,
        "eval_subset_size": EVAL_SUBSET_SIZE,
        "fgsm_epsilons": FGSM_EPSILONS,
        "pgd_epsilons": PGD_EPSILONS,
        "pgd_steps": PGD_STEPS,
        "random_noise_sigmas": NOISE_EPSILONS,
        "cw_sample_size": CW_SAMPLE_SIZE,
        "cw_max_iter": CW_MAX_ITER,
        "gradient_generator_epochs": GENERATOR_EPOCHS,
        "adversarial_training_epsilons": ADVERSARIAL_TRAINING_EPSILONS,
        "adversarial_training_size": ADV_TRAIN_SIZE,
        "sanitizer_step": SANITIZER_STEP,
        "epochs": {"dnn": EPOCHS_DNN, "cnn": EPOCHS_CNN, "lstm": EPOCHS_LSTM},
        "distillation_epochs": DISTILL_EPOCHS,
        "latency": {"warmup_runs": LATENCY_WARMUP, "measured_runs": LATENCY_RUNS},
        "attack_targeted": True,
        "target_class": TARGET_CLASS_NORMAL,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def predict_probs(model, X: np.ndarray, device, batch_size: int = 4096) -> np.ndarray:
    """Softmax probabilities for a numpy array, in eval mode and without gradients."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            out.append(torch.softmax(model(batch), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def predict_labels(model, X: np.ndarray, device, sanitizer: DefensiveInputSanitizer = None,
                   mutable_mask: np.ndarray = None) -> np.ndarray:
    if sanitizer is not None:
        X = sanitizer.sanitize_np(X, mutable_mask)
    return np.argmax(predict_probs(model, X, device), axis=1)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(np.asarray(X)), torch.from_numpy(np.asarray(y)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      generator=torch_generator(seed) if shuffle else None)


def build_attack_metadata(eps=None, max_iter=None, attack_source="undefended") -> dict:
    meta = {
        "attack_targeted": True,
        "target_class": TARGET_CLASS_NORMAL,
        "attack_source": attack_source,
    }
    if eps is not None:
        meta["eps"] = float(eps)
    if max_iter is not None:
        meta["max_iter"] = int(max_iter)
    return meta


def attack_name_parts(name: str):
    """('fgsm_eps_0.05' | 'pgd_eps_0.1' | ...) -> (family, eps or None, iter or None)."""
    if name.startswith("fgsm_eps_"):
        return "fgsm", float(name.replace("fgsm_eps_", "")), None
    if name.startswith("pgd_eps_"):
        return "pgd", float(name.replace("pgd_eps_", "")), PGD_STEPS
    if name.startswith("random_noise_sigma_"):
        return "random_noise", float(name.replace("random_noise_sigma_", "")), None
    return name, None, None


class _SanitizedForward(nn.Module):
    """Model wrapper with a BPDA input sanitizer (used for adaptive C&W)."""

    def __init__(self, model: nn.Module, sanitizer: DefensiveInputSanitizer, mutable_mask: np.ndarray):
        super().__init__()
        self.model = model
        self.sanitizer = sanitizer
        self.register_buffer("mask", torch.as_tensor(np.asarray(mutable_mask), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.sanitizer.sanitize_torch_bpda(x, self.mask.to(x.device))
        return self.model(x)


def maybe_load(path: str, meta_path: str, expected_meta: dict):
    """Load a checkpoint only when its sidecar metadata matches the current protocol."""
    if not (os.path.exists(path) and os.path.exists(meta_path)):
        return None
    with open(meta_path) as f:
        meta = json.load(f)
    if meta != expected_meta:
        return None
    return path


def save_meta(meta_path: str, expected_meta: dict):
    with open(meta_path, "w") as f:
        json.dump(expected_meta, f, indent=4)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run(seed: int = SEED, fast: bool = False, device: torch.device = None) -> dict:
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    eval_size = 500 if fast else EVAL_SUBSET_SIZE
    adv_train_size = 2000 if fast else ADV_TRAIN_SIZE
    epochs = {"dnn": 1 if fast else EPOCHS_DNN, "cnn": 1 if fast else EPOCHS_CNN,
              "lstm": 1 if fast else EPOCHS_LSTM}
    cw_size = 50 if fast else CW_SAMPLE_SIZE
    generator_epochs = 1 if fast else GENERATOR_EPOCHS
    distill_epochs = 1 if fast else DISTILL_EPOCHS
    latency_runs = 50 if fast else LATENCY_RUNS
    pgd_steps = 3 if fast else PGD_STEPS

    print("=" * 82)
    print(f"CAPSTONE NIDS ADVERSARIAL ROBUSTNESS & DEFENSE PIPELINE  (seed={seed}, protocol={PROTOCOL_VERSION})")
    print("=" * 82)
    print(f"Device: {device} | threads: {torch.get_num_threads()} | fast_mode: {fast}")

    run_models_dir = os.path.join(MODELS_DIR, f"seed_{seed}")
    os.makedirs(run_models_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    expected_meta = {
        "protocol": PROTOCOL_VERSION,
        "preprocessing_protocol": PREPROCESSING_PROTOCOL,
        "seed": int(seed),
        "fast": bool(fast),
        "epochs": epochs,
        "adv_train_size": adv_train_size,
        "sanitizer_step": SANITIZER_STEP,
    }

    # ------------------------------------------------------------------
    # STEP 1: DATA PREPARATION (train / validation split before fitting)
    # ------------------------------------------------------------------
    print("\n>>> STEP 1: Dataset preparation (leakage-free train/validation split)")
    dataset_meta = preprocess_nsl_kdd(
        os.path.join(RAW_DIR, "KDDTrain+.txt"),
        os.path.join(RAW_DIR, "KDDTest+.txt"),
        PROCESSED_DIR,
        seed=seed,
        val_size=VAL_SIZE,
    )
    data = load_processed(PROCESSED_DIR)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    mutable_mask = data["mutable_mask"]
    input_dim = X_train.shape[1]
    scaler = joblib.load(os.path.join(PROCESSED_DIR, "scaler.joblib"))
    encoder = joblib.load(os.path.join(PROCESSED_DIR, "encoder.joblib"))
    raw_numeric = np.load(os.path.join(PROCESSED_DIR, "X_test_raw_numeric.npy"))
    raw_categorical = np.load(os.path.join(PROCESSED_DIR, "X_test_raw_categorical.npy"))
    print(f"Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape} | "
          f"mutable {int(mutable_mask.sum())} / immutable {int((1 - mutable_mask).sum())}")

    # ------------------------------------------------------------------
    # STEP 2: BASELINE TRAINING (train portion only)
    # ------------------------------------------------------------------
    print("\n>>> STEP 2: Baseline training on the train portion (validation split + test)")
    clean_report = {}

    # Random Forest
    rf_path = os.path.join(run_models_dir, "baseline_rf.joblib")
    rf_meta_path = rf_path + ".meta.json"
    if maybe_load(rf_path, rf_meta_path, expected_meta):
        print("Loading cached Random Forest for this seed/protocol...")
        rf = joblib.load(rf_path)
    else:
        print("Training Random Forest...")
        rf = get_random_forest(random_state=seed)
        rf.fit(X_train, y_train)
        joblib.dump(rf, rf_path)
        save_meta(rf_meta_path, expected_meta)

    rf_val_pred = rf.predict(X_val)
    rf_test_pred = rf.predict(X_test)
    clean_report["RandomForest"] = {
        "validation_split": compute_metrics(y_val, rf_val_pred),
        "test": compute_metrics(y_test, rf_test_pred),
    }

    # Neural models
    def train_or_load(name, model, epochs_n, batch_size=256):
        path = os.path.join(run_models_dir, f"baseline_{name}.pt")
        meta_path = path + ".meta.json"
        if maybe_load(path, meta_path, expected_meta):
            print(f"Loading cached {name.upper()} for this seed/protocol...")
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.to(device).eval()
            return model
        print(f"Training {name.upper()} ({epochs_n} epochs)...")
        set_seed(seed)
        loader = make_loader(X_train, y_train, batch_size=batch_size, shuffle=True, seed=seed)
        model = train_torch_model(model, loader, None, device, epochs=epochs_n)
        torch.save(model.state_dict(), path)
        save_meta(meta_path, expected_meta)
        return model

    dnn = train_or_load("dnn", DNNModel(input_dim=input_dim, num_classes=2), epochs["dnn"])
    cnn = train_or_load("cnn", CNN1DModel(input_dim=input_dim, num_classes=2), epochs["cnn"])
    lstm = train_or_load("lstm", LSTMModel(input_dim=input_dim, hidden_dim=64, num_layers=1,
                                           num_classes=2), epochs["lstm"], batch_size=512)

    for name, model in (("DNN", dnn), ("CNN", cnn), ("LSTM", lstm)):
        clean_report[name] = {
            "validation_split": compute_metrics(y_val, predict_labels(model, X_val, device)),
            "test": compute_metrics(y_test, predict_labels(model, X_test, device)),
        }

    for name, res in clean_report.items():
        print(f" [{name:<12}] val acc {res['validation_split']['accuracy'] * 100:.2f}% | "
              f"test acc {res['test']['accuracy'] * 100:.2f}% | test recall {res['test']['recall'] * 100:.2f}% | "
              f"test FPR {res['test']['fpr'] * 100:.2f}%")

    # ------------------------------------------------------------------
    # STEP 3: EVALUATION SUBSET + TARGETED ATTACKS ON THE UNDEFENDED MODEL
    # ------------------------------------------------------------------
    print("\n>>> STEP 3: Targeted attack generation (malicious -> Normal) on the undefended DNN")
    rng = np.random.default_rng(seed)
    eval_idx = np.sort(rng.choice(len(X_test), size=min(eval_size, len(X_test)), replace=False))
    x_eval, y_eval = X_test[eval_idx], y_test[eval_idx]
    malicious_mask_eval = y_eval == 1
    x_eval_malicious = x_eval[malicious_mask_eval]
    print(f"Evaluation subset: {len(eval_idx)} test samples ({int(malicious_mask_eval.sum())} malicious), "
          f"seeded sample of KDDTest+ (indices stored in results JSON)")

    sanitizer = DefensiveInputSanitizer(step_size=SANITIZER_STEP)

    def generate_attacks_for(model, sanitizer_for_attack=None, note="undefended"):
        transform = sanitizer_for_attack.as_torch_transform(mutable_mask, bpda=True) \
            if sanitizer_for_attack is not None else None
        fgsm = generate_fgsm_attacks(model, x_eval, y_eval, FGSM_EPSILONS, mutable_mask,
                                     device=device, input_transform=transform)
        pgd = generate_pgd_attacks(model, x_eval, y_eval, PGD_EPSILONS, mutable_mask,
                                   device=device, max_iter=pgd_steps, input_transform=transform,
                                   seed=seed)
        print(f"  generated {len(fgsm)} FGSM + {len(pgd)} PGD sets ({note})")
        return {**fgsm, **pgd}

    def evaluate_attack_sets(model, attack_sets, y_true, clean_pred, attack_source,
                             sanitizer_for_eval=None, prefix=""):
        out = {}
        for name, x_adv in attack_sets.items():
            adv_pred = predict_labels(model, x_adv, device, sanitizer=sanitizer_for_eval,
                                      mutable_mask=mutable_mask)
            family, eps, iters = attack_name_parts(name)
            name = f"{prefix}{name}"
            metrics = compute_evasion_metrics(y_true, clean_pred, adv_pred)
            metrics.update(build_attack_metadata(eps=eps, max_iter=iters, attack_source=attack_source))
            metrics["attack_family"] = family
            out[name] = metrics
        return out

    # Clean predictions on the evaluation subset
    clean_pred_undefended = predict_labels(dnn, x_eval, device)
    clean_eval_metrics = compute_metrics(y_eval, clean_pred_undefended)

    undefended_attacks = generate_attacks_for(dnn)

    print("  random-noise control...")
    noise_control_np = generate_random_noise_control(x_eval, NOISE_EPSILONS, mutable_mask, seed=seed)

    print(f"  targeted C&W L2 on {cw_size} samples...")
    cw_dict = generate_cw_attacks(get_art_pytorch_classifier(dnn, input_dim=input_dim, num_classes=2),
                                  x_eval, y_eval, mutable_mask, max_iter=CW_MAX_ITER,
                                  sample_size=cw_size, target_class=TARGET_CLASS_NORMAL)

    print("  exploratory gradient-based generator...")
    gan_dict = train_and_generate_gradient_generator(dnn, x_eval_malicious, mutable_mask,
                                                     epochs=generator_epochs, device=device, seed=seed)

    # ------------------------------------------------------------------
    # STEP 4: EVALUATION ON THE UNDEFENDED MODEL (corrected ASR)
    # ------------------------------------------------------------------
    print("\n>>> STEP 4: Robustness evaluation of the undefended DNN")
    baseline_adv_results = evaluate_attack_sets(dnn, undefended_attacks, y_eval,
                                                clean_pred_undefended, "undefended")

    # C&W on its own subset (same clean predictions restricted to that subset)
    cw_clean_pred = clean_pred_undefended[:len(cw_dict["clean_subset"])]
    cw_adv_pred = predict_labels(dnn, cw_dict["cw_l2"], device)
    cw_metrics = compute_evasion_metrics(cw_dict["y_subset"], cw_clean_pred, cw_adv_pred)
    cw_metrics.update(build_attack_metadata(max_iter=CW_MAX_ITER, attack_source="undefended"))
    cw_metrics["attack_family"] = "cw_l2"
    baseline_adv_results["cw_l2"] = cw_metrics

    # Exploratory generator on the malicious subset
    gen_clean_pred = clean_pred_undefended[malicious_mask_eval]
    gen_adv_pred = predict_labels(dnn, gan_dict["gradient_generator"], device)
    gen_metrics = compute_evasion_metrics(y_eval[malicious_mask_eval], gen_clean_pred, gen_adv_pred)
    gen_metrics.update(build_attack_metadata(attack_source="undefended"))
    gen_metrics["attack_family"] = "gradient_generator_exploratory"
    gen_metrics["note"] = ("Gradient-based generator trained against the frozen undefended DNN; "
                           "no discriminator, not a GAN. Exploratory only.")
    baseline_adv_results["gradient_generator_exploratory"] = gen_metrics

    # Random-noise control
    noise_results = {}
    for name, x_noisy in noise_control_np.items():
        adv_pred = predict_labels(dnn, x_noisy, device)
        metrics = compute_evasion_metrics(y_eval, clean_pred_undefended, adv_pred)
        _, eps, _ = attack_name_parts(name)
        metrics.update(build_attack_metadata(eps=eps, attack_source="undefended"))
        metrics["attack_family"] = "random_noise"
        metrics["note"] = "Gaussian noise control, std = eps, mutable features only. Not an attack."
        noise_results[name] = metrics

    for name, m in baseline_adv_results.items():
        print(f"  [undefended vs {name:<32}] acc {m['accuracy'] * 100:6.2f}% | "
              f"ASR {m['attack_success_rate_percent']:6.2f}% ({m['n_flipped']}/{m['n_eligible']}) | "
              f"FNR {m['fnr'] * 100:6.2f}%")

    # ------------------------------------------------------------------
    # STEP 5: DEFENSES (each attacked adaptively and with transferred attacks)
    # ------------------------------------------------------------------
    print("\n>>> STEP 5: Defense training and ADAPTIVE evaluation")

    # 5.1 Adversarial-training data from the TRAIN portion
    print(f"Generating multi-epsilon adversarial training data from {adv_train_size} TRAIN samples...")
    x_tr = X_train[:adv_train_size]
    y_tr = y_train[:adv_train_size]
    fgsm_train = generate_fgsm_attacks(dnn, x_tr, y_tr, ADVERSARIAL_TRAINING_EPSILONS[:2], mutable_mask,
                                       device=device)
    pgd_train = generate_pgd_attacks(dnn, x_tr, y_tr, [ADVERSARIAL_TRAINING_EPSILONS[2]], mutable_mask,
                                     device=device, max_iter=pgd_steps, seed=seed)
    adv_train_sets = [fgsm_train["fgsm_eps_0.01"], fgsm_train["fgsm_eps_0.05"],
                      pgd_train[f"pgd_eps_{ADVERSARIAL_TRAINING_EPSILONS[2]}"]]

    # 5.2 Adversarial training WITHOUT sanitizer (train == test distribution)
    at_path = os.path.join(run_models_dir, "defended_adversarial_training.pt")
    at_meta = at_path + ".meta.json"
    if maybe_load(at_path, at_meta, expected_meta):
        at_model = DNNModel(input_dim=input_dim, num_classes=2)
        at_model.load_state_dict(torch.load(at_path, map_location=device, weights_only=True))
        at_model.to(device).eval()
        print("Loaded cached adversarial-training model")
    else:
        at_model = train_adversarial_hybrid(
            model=dnn, X_train_clean=x_tr, y_train_clean=y_tr, X_train_adv=adv_train_sets,
            mutable_mask=mutable_mask, device=device, epochs=max(1, epochs["dnn"] // 2),
            sanitizer=None,  # no preservation: this config is trained and tested on raw features
            seed=seed,
        )
        torch.save(at_model.state_dict(), at_path)
        save_meta(at_meta, expected_meta)

    # 5.3 Hybrid model: adversarial training on SANITIZED inputs, sanitizer at test time
    hybrid_path = os.path.join(run_models_dir, "defended_hybrid_at_sanitizer.pt")
    hybrid_meta = hybrid_path + ".meta.json"
    if maybe_load(hybrid_path, hybrid_meta, expected_meta):
        hybrid_model = DNNModel(input_dim=input_dim, num_classes=2)
        hybrid_model.load_state_dict(torch.load(hybrid_path, map_location=device, weights_only=True))
        hybrid_model.to(device).eval()
        print("Loaded cached hybrid model")
    else:
        hybrid_model = train_adversarial_hybrid(
            model=dnn, X_train_clean=x_tr, y_train_clean=y_tr, X_train_adv=adv_train_sets,
            mutable_mask=mutable_mask, device=device, epochs=max(1, epochs["dnn"] // 2),
            sanitizer=sanitizer, seed=seed,
        )
        torch.save(hybrid_model.state_dict(), hybrid_path)
        save_meta(hybrid_meta, expected_meta)

    # 5.4 Distilled student (true teacher -> student soft-label distillation)
    dist_path = os.path.join(run_models_dir, "defended_distilled_student.pt")
    dist_meta = dist_path + ".meta.json"
    if maybe_load(dist_path, dist_meta, expected_meta):
        distilled = DNNModel(input_dim=input_dim, num_classes=2)
        distilled.load_state_dict(torch.load(dist_path, map_location=device, weights_only=True))
        distilled.to(device).eval()
        print("Loaded cached distilled student")
    else:
        set_seed(seed)
        distilled = train_distilled_student(
            teacher=dnn, student=DNNModel(input_dim=input_dim, num_classes=2),
            X_train=X_train, y_train=y_train, device=device, temperature=5.0,
            alpha=0.5, epochs=distill_epochs, seed=seed,
        )
        torch.save(distilled.state_dict(), dist_path)
        save_meta(dist_meta, expected_meta)

    # 5.5 Temperature scaling (calibration only) fitted on the validation split
    temp_dnn = TemperatureScaledModel(dnn)
    t_dnn = temp_dnn.fit_temperature(X_val, y_val, device=device)
    temp_hybrid = TemperatureScaledModel(hybrid_model)
    t_hybrid = temp_hybrid.fit_temperature(X_val, y_val, device=device)
    print(f"Fitted temperatures on validation split: baseline DNN T={t_dnn}, hybrid T={t_hybrid}")

    # 5.6 Attack + evaluate every defense configuration
    defense_configs = {
        "adversarial_training": {"model": at_model, "sanitizer": None, "temperature": None},
        "input_sanitizer": {"model": dnn, "sanitizer": sanitizer, "temperature": None},
        "temperature_scaled": {"model": temp_dnn, "sanitizer": None, "temperature": t_dnn},
        "distilled_student": {"model": distilled, "sanitizer": None, "temperature": None},
        "hybrid_at_sanitizer": {"model": temp_hybrid, "sanitizer": sanitizer, "temperature": t_hybrid},
    }

    defense_results = {}
    for name, cfg in defense_configs.items():
        model = cfg["model"]
        eval_sanitizer = cfg["sanitizer"]
        print(f"\n  --- Defense config: {name} "
              f"(sanitizer={'yes' if eval_sanitizer else 'no'}, temperature={cfg['temperature']}) ---")
        clean_pred = predict_labels(model, x_eval, device, sanitizer=eval_sanitizer,
                                    mutable_mask=mutable_mask)

        # (a) transferred attacks generated on the undefended model
        transferred = evaluate_attack_sets(model, undefended_attacks, y_eval, clean_pred,
                                           attack_source="undefended",
                                           sanitizer_for_eval=eval_sanitizer, prefix="transfer_")
        # (b) FRESH adaptive attacks generated against THIS configuration
        adaptive_sets = generate_attacks_for(model, sanitizer_for_attack=eval_sanitizer,
                                             note=f"adaptive on {name}")
        adaptive = evaluate_attack_sets(model, adaptive_sets, y_eval, clean_pred,
                                        attack_source="adaptive_on_defense",
                                        sanitizer_for_eval=eval_sanitizer, prefix="adaptive_")

        entry = {
            "attack_source": "adaptive_on_defense",
            "sanitizer": bool(eval_sanitizer is not None),
            "temperature": cfg["temperature"],
            "clean": {**compute_metrics(y_eval, clean_pred),
                      "attack_source": "clean"},
            "attacks": {**adaptive, **transferred},
        }

        # Adaptive C&W and exploratory generator for the combined hybrid config (and
        # for the sanitizer-only config, to show BPDA-aware optimisation).
        if name in ("hybrid_at_sanitizer", "input_sanitizer"):
            cw_source_model = model
            cw_classifier = get_art_pytorch_classifier(
                _SanitizedForward(cw_source_model, eval_sanitizer, mutable_mask)
                if eval_sanitizer is not None else cw_source_model,
                input_dim=input_dim, num_classes=2,
            )
            print(f"  targeted C&W L2 (adaptive, {cw_size} samples)...")
            cw_adaptive = generate_cw_attacks(cw_classifier, x_eval, y_eval, mutable_mask,
                                              max_iter=CW_MAX_ITER, sample_size=cw_size,
                                              target_class=TARGET_CLASS_NORMAL)
            cw_pred = predict_labels(model, cw_adaptive["cw_l2"], device, sanitizer=eval_sanitizer,
                                     mutable_mask=mutable_mask)
            cw_clean_pred = clean_pred[:len(cw_adaptive["clean_subset"])]
            cw_metrics = compute_evasion_metrics(cw_adaptive["y_subset"], cw_clean_pred, cw_pred)
            cw_metrics.update(build_attack_metadata(max_iter=CW_MAX_ITER,
                                                    attack_source="adaptive_on_defense"))
            cw_metrics["attack_family"] = "cw_l2"
            entry["attacks"]["adaptive_cw_l2"] = cw_metrics

            gen_model = train_and_generate_gradient_generator(model, x_eval_malicious, mutable_mask,
                                                              epochs=generator_epochs, device=device,
                                                              seed=seed)
            gen_pred = predict_labels(model, gen_model["gradient_generator"], device,
                                      sanitizer=eval_sanitizer, mutable_mask=mutable_mask)
            gen_clean_pred = clean_pred[malicious_mask_eval]
            gen_metrics = compute_evasion_metrics(y_eval[malicious_mask_eval], gen_clean_pred, gen_pred)
            gen_metrics.update(build_attack_metadata(attack_source="adaptive_on_defense"))
            gen_metrics["attack_family"] = "gradient_generator_exploratory"
            gen_metrics["note"] = ("Gradient-based generator retrained against this configuration; "
                                   "no discriminator, not a GAN. Exploratory only.")
            entry["attacks"]["adaptive_gradient_generator_exploratory"] = gen_metrics

        defense_results[name] = entry
        for key, m in entry["attacks"].items():
            print(f"    {key:<46} ASR {m['attack_success_rate_percent']:6.2f}% | "
                  f"acc {m['accuracy'] * 100:5.2f}% | FNR {m['fnr'] * 100:5.2f}%")

    # Random-noise control evaluated on the hybrid config as well
    noise_hybrid = {}
    for name, x_noisy in noise_control_np.items():
        adv_pred = predict_labels(hybrid_model, x_noisy, device, sanitizer=sanitizer,
                                  mutable_mask=mutable_mask)
        cp = predict_labels(hybrid_model, x_eval, device, sanitizer=sanitizer, mutable_mask=mutable_mask)
        metrics = compute_evasion_metrics(y_eval, cp, adv_pred)
        _, eps, _ = attack_name_parts(name)
        metrics.update(build_attack_metadata(eps=eps, attack_source="undefended"))
        metrics["attack_family"] = "random_noise"
        metrics["note"] = "Gaussian noise control, std = eps, mutable features only. Not an attack."
        noise_hybrid[name] = metrics

    # ------------------------------------------------------------------
    # TRANSFERABILITY (attacks crafted on the DNN, evaluated on other models)
    # ------------------------------------------------------------------
    print("\n>>> Cross-model transferability")
    transfer_models = {"RandomForest": ("rf", rf), "CNN": ("torch", cnn), "LSTM": ("torch", lstm)}
    transfer_results = {}
    clean_acc = {
        "RandomForest": float(np.mean(rf.predict(x_eval) == y_eval)),
        "CNN": float(np.mean(predict_labels(cnn, x_eval, device) == y_eval)),
        "LSTM": float(np.mean(predict_labels(lstm, x_eval, device) == y_eval)),
    }
    for target, (kind, model) in transfer_models.items():
        transfer_results[target] = {"clean_accuracy": clean_acc[target], "attacks": {}}
        for attack_name, x_adv in undefended_attacks.items():
            preds = model.predict(x_adv) if kind == "rf" else predict_labels(model, x_adv, device)
            transfer_results[target]["attacks"][attack_name] = {
                "accuracy": float(np.mean(preds == y_eval)),
                "accuracy_drop_percent": float((clean_acc[target] - np.mean(preds == y_eval)) * 100.0),
                "attack_source": "undefended",
                "attack_targeted": True,
                "target_class": TARGET_CLASS_NORMAL,
            }
        print(f"  {target:<12} clean {clean_acc[target] * 100:5.2f}% -> "
              + " | ".join(f"{k}: {v['accuracy'] * 100:5.2f}%" for k, v in transfer_results[target]["attacks"].items()))

    # ------------------------------------------------------------------
    # STEP 6: END-TO-END LATENCY (preprocessing -> sanitizer -> model)
    # ------------------------------------------------------------------
    print("\n>>> STEP 6: End-to-end CPU latency benchmark (single packet path)")
    feasibility = {
        "baseline_dnn": benchmark_end_to_end_latency(
            dnn, raw_numeric, raw_categorical, scaler, encoder, mutable_mask, sanitizer=None,
            warmup_runs=LATENCY_WARMUP, measured_runs=latency_runs),
        "hybrid_hybrid_at_sanitizer": benchmark_end_to_end_latency(
            hybrid_model, raw_numeric, raw_categorical, scaler, encoder, mutable_mask,
            sanitizer=sanitizer, warmup_runs=LATENCY_WARMUP, measured_runs=latency_runs),
    }
    for key, val in feasibility.items():
        print(f"  {key:<28} median {val['median_latency_ms']:.4f} ms | p95 {val['p95_latency_ms']:.4f} ms | "
              f"throughput {val['throughput_samples_per_sec']:.0f} samples/s")

    # ------------------------------------------------------------------
    # ASSEMBLE RESULTS
    # ------------------------------------------------------------------
    results = {
        "meta": {
            "protocol_version": PROTOCOL_VERSION,
            "seed": int(seed),
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "device": str(device),
            "fast_mode": bool(fast),
            "attack_targeted": True,
            "target_class": TARGET_CLASS_NORMAL,
            "num_test_samples": int(len(X_test)),
            "config": config_dict(),
        },
        "step_1_dataset_meta": dataset_meta,
        "evaluation_subset": {
            "size": int(len(eval_idx)),
            "malicious": int(malicious_mask_eval.sum()),
            "sampling": "numpy.random.default_rng(seed).choice(len(X_test), size, replace=False), sorted",
            "seed": int(seed),
            "indices": [int(i) for i in eval_idx],
        },
        "step_2_clean_baseline": clean_report,
        "step_3_and_4_baseline_adversarial": baseline_adv_results,
        "random_noise_control": {
            "undefended": noise_results,
            "hybrid_at_sanitizer": noise_hybrid,
        },
        "step_5_defense_evaluation": defense_results,
        "step_5_hybrid_defended_adversarial": defense_results["hybrid_at_sanitizer"],
        "transferability": transfer_results,
        "step_6_feasibility_benchmarks": feasibility,
        "temperature_scaling": {
            "baseline_dnn_T": t_dnn,
            "hybrid_T": t_hybrid,
            "note": ("Temperature scaling is calibration: it does not change argmax predictions "
                     "and therefore does not change any robustness metric."),
        },
    }
    return results


def write_results(results: dict, seed: int, fast: bool = False):
    """
    Write the run to results/seed_<seed>.json.

    Smoke runs (`--fast`) write to results/seed_<seed>_fast.json and never mirror
    the canonical file, so a quick test can never overwrite reportable numbers.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = "_fast" if fast else ""
    path = os.path.join(RESULTS_DIR, f"seed_{seed}{suffix}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    if fast:
        print(f"\nFAST smoke-run results written to {path} (not aggregated, not reportable)")
        return path
    if seed == SEED:
        with open(os.path.join(RESULTS_DIR, "capstone_pipeline_results.json"), "w") as f:
            json.dump(results, f, indent=2)
    print(f"\nResults written to {path}")
    if seed == SEED:
        print("Also mirrored to results/capstone_pipeline_results.json")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Adversarial robustness NIDS pipeline (methodology v1)")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed for a single run")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="run the pipeline for several seeds and (optionally) summarise")
    parser.add_argument("--fast", action="store_true",
                        help="reduced sample counts / epochs for smoke tests. Never use for reported numbers.")
    parser.add_argument("--summarize", action="store_true",
                        help="after running, aggregate results/seed_*.json into results/summary.json")
    args = parser.parse_args(argv)

    seeds = args.seeds if args.seeds else [args.seed]
    for seed in seeds:
        results = run(seed=seed, fast=args.fast)
        write_results(results, seed, fast=args.fast)

    if args.summarize:
        from src.evaluation.summarize_results import summarize
        summary = summarize(RESULTS_DIR)
        print(f"Summary written for seeds: {summary['seeds']}")


if __name__ == "__main__":
    main()
