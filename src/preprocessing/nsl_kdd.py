"""
NSL-KDD Preprocessing Pipeline
Strictly designed to prevent data leakage:
- KDDTrain+ is split into train / validation BEFORE any transformer is fitted.
- OneHotEncoder & MinMaxScaler are fitted ONLY on the train portion.
- The validation and test splits are transformed with the fitted encoders/scalers.
- Maps 39+ individual attack classes into 5 macro-classes (Normal, DoS, Probe, R2L, U2R)
  as well as binary classification (Normal: 0, Attack: 1).
- Generates traffic constraint masks (immutable features like protocol, service, flags vs mutable statistical features).
"""

import os
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# NSL-KDD 41 features + label + difficulty
COL_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
NUMERICAL_COLS = [col for col in COL_NAMES if col not in CATEGORICAL_COLS + ["label", "difficulty_level"]]

# Fixed categorical schema for NSL-KDD (values present in KDDTrain+).
# Categories are declared explicitly so that the 122-dimensional feature space is
# identical across seeds/splits. This is a protocol vocabulary (a schema), not a
# statistic: no label or value distribution from the validation/test splits is
# used. Unseen values at transform time map to an all-zero one-hot block.
CATEGORICAL_VOCABULARY = {
    "protocol_type": ["icmp", "tcp", "udp"],
    "service": [
        "IRC", "X11", "Z39_50", "aol", "auth", "bgp", "courier", "csnet_ns", "ctf", "daytime",
        "discard", "domain", "domain_u", "echo", "eco_i", "ecr_i", "efs", "exec", "finger",
        "ftp", "ftp_data", "gopher", "harvest", "hostnames", "http", "http_2784",
        "http_443", "http_8001", "imap4", "iso_tsap",
        "klogin", "kshell", "ldap", "link", "login", "mtp", "name", "netbios_dgm",
        "netbios_ns", "netbios_ssn", "netstat", "nnsp", "nntp", "ntp_u", "other", "pm_dump",
        "pop_2", "pop_3", "printer", "private", "red_i", "remote_job", "rje", "shell", "smtp",
        "sql_net", "ssh", "sunrpc", "supdup", "systat", "telnet", "tftp_u", "tim_i", "time",
        "urh_i", "urp_i", "uucp", "uucp_path", "vmnet", "whois",
    ],
    "flag": ["OTH", "REJ", "RSTO", "RSTOS0", "RSTR", "S0", "S1", "S2", "S3", "SF", "SH"],
}

# Preprocessing protocol identifier. Bump it whenever the split/transform logic
# changes so cached arrays and model checkpoints from an older protocol are not
# silently reused.
PREPROCESSING_PROTOCOL = "improve-v1-train-val-split-before-fit"

# Attack Mapping to 5 Classes
ATTACK_MAP = {
    "normal": "Normal",
    # DoS
    "neptune": "DoS", "back": "DoS", "land": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS", "processtable": "DoS",
    "udpstorm": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R"
}

CLASS_TO_IDX = {"Normal": 0, "DoS": 1, "Probe": 2, "R2L": 3, "U2R": 4}


def load_raw_data(train_path: str, test_path: str):
    """Load train and test NSL-KDD raw dataframes."""
    df_train = pd.read_csv(train_path, names=COL_NAMES, header=None)
    df_test = pd.read_csv(test_path, names=COL_NAMES, header=None)
    return df_train, df_test


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add cleaned label columns (macro-class, binary label, multi-class index)."""
    df = df.copy()
    df["label_clean"] = df["label"].astype(str).str.lower().str.strip()
    df["attack_class"] = df["label_clean"].map(lambda x: ATTACK_MAP.get(x, "Unknown"))
    df["binary_label"] = (df["attack_class"] != "Normal").astype(int)
    df["multi_label"] = df["attack_class"].map(lambda x: CLASS_TO_IDX.get(x, -1))
    return df


def split_raw_train(df_train: pd.DataFrame, val_size: float = 0.15, seed: int = 42):
    """
    Split the raw KDDTrain+ dataframe into a train portion and a validation portion.

    This happens BEFORE the encoder/scaler are fitted so that the transforms never
    see the validation rows.
    """
    idx = np.arange(len(df_train))
    train_idx, val_idx = train_test_split(
        idx,
        test_size=val_size,
        stratify=df_train["binary_label"].values,
        random_state=seed,
        shuffle=True,
    )
    return df_train.iloc[train_idx].reset_index(drop=True), df_train.iloc[val_idx].reset_index(drop=True)


def build_mutable_mask(feature_names, n_features: int) -> np.ndarray:
    """
    Traffic-constraint mask used by adversarial generation.

    1 = feature is mutable (continuous statistical counters that an attacker can
        influence without breaking protocol semantics).
    0 = feature is immutable / functional (binary protocol flags, one-hot protocol,
        service and connection-flag columns).
    """
    mutable_mask = np.ones(n_features, dtype=np.float32)

    # Discrete functional features in numerical cols: 'land', 'logged_in', 'root_shell',
    # 'su_attempted', 'is_host_login', 'is_guest_login'
    discrete_functional = ["land", "logged_in", "root_shell", "su_attempted",
                           "is_host_login", "is_guest_login"]
    for col in discrete_functional:
        if col in feature_names:
            mutable_mask[feature_names.index(col)] = 0.0

    # All one-hot encoded categorical features are immutable during continuous
    # gradient perturbation (flipping them changes the packet's protocol/service).
    mutable_mask[len(NUMERICAL_COLS):] = 0.0
    return mutable_mask


def transform_features(df: pd.DataFrame, scaler: MinMaxScaler, encoder: OneHotEncoder):
    """Apply the fitted scaler/encoder to a raw dataframe and return float32 features."""
    # NumPy inputs (not DataFrames) keep the per-packet transform free of pandas
    # overhead and of sklearn feature-name bookkeeping.
    scaled = scaler.transform(df[NUMERICAL_COLS].values)
    encoded = encoder.transform(df[CATEGORICAL_COLS].values)

    # The scaler was fitted on the train portion only. Rows outside the fitted
    # range (validation/test splits contain unseen extreme counters) can therefore
    # fall outside [0, 1]; clip so every downstream component (attacks, sanitizer,
    # ART clip_values) shares one well-defined feature domain.
    scaled = np.clip(scaled, 0.0, 1.0)
    return np.hstack([scaled, encoded]).astype(np.float32)


def preprocess_nsl_kdd(train_path: str, test_path: str, output_dir: str,
                       seed: int = 42, val_size: float = 0.15):
    """
    Execute full preprocessing pipeline on NSL-KDD:
    1. Clean / strip label names and build binary labels
    2. Split KDDTrain+ into train / validation (stratified, seeded)
    3. Fit OneHotEncoder on the TRAIN portion only, transform train/val/test
    4. Fit MinMaxScaler on the TRAIN portion only, transform train/val/test, clip to [0, 1]
    5. Save preprocessed arrays, encoders, scalers, constraint masks and raw test
       feature rows (used by the per-packet latency benchmark)

    Returns a metadata dict describing the split.
    """
    os.makedirs(output_dir, exist_ok=True)
    df_train_raw, df_test_raw = load_raw_data(train_path, test_path)

    for name, df in (("train", df_train_raw), ("test", df_test_raw)):
        if df.isna().any().any():
            raise ValueError(f"Raw NSL-KDD {name} file contains missing values / column misalignment")

    # 1. Labels
    df_train_raw = add_labels(df_train_raw)
    df_test_raw = add_labels(df_test_raw)

    # 2. Split KDDTrain+ BEFORE fitting anything (prevents validation leakage)
    df_train, df_val = split_raw_train(df_train_raw, val_size=val_size, seed=seed)

    # 3. Categorical encoding (fit ONLY on the train portion)
    encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore",
        categories=[CATEGORICAL_VOCABULARY[c] for c in CATEGORICAL_COLS],
    )
    # Fit on the train portion only: the encoder learns nothing beyond the declared
    # vocabulary, so no validation/test information enters the transform.
    encoder.fit(df_train[CATEGORICAL_COLS].values)

    # 4. Numerical scaling (fit ONLY on the train portion)
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(df_train[NUMERICAL_COLS].values)

    X_train = transform_features(df_train, scaler, encoder)
    X_val = transform_features(df_val, scaler, encoder)
    X_test = transform_features(df_test_raw, scaler, encoder)

    all_feature_names = NUMERICAL_COLS + encoder.get_feature_names_out(CATEGORICAL_COLS).tolist()
    assert X_train.shape[1] == len(all_feature_names) == 122

    # 5. Targets
    y_train_bin = df_train["binary_label"].values.astype(np.int64)
    y_val_bin = df_val["binary_label"].values.astype(np.int64)
    y_test_bin = df_test_raw["binary_label"].values.astype(np.int64)

    y_train_multi = df_train["multi_label"].values.astype(np.int64)
    y_val_multi = df_val["multi_label"].values.astype(np.int64)
    y_test_multi = df_test_raw["multi_label"].values.astype(np.int64)

    # 6. Traffic constraint mask
    mutable_mask = build_mutable_mask(all_feature_names, X_train.shape[1])

    # 7. Persist processed data & artifacts
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "X_val.npy"), X_val)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_train_bin.npy"), y_train_bin)
    np.save(os.path.join(output_dir, "y_val_bin.npy"), y_val_bin)
    np.save(os.path.join(output_dir, "y_test_bin.npy"), y_test_bin)
    np.save(os.path.join(output_dir, "y_train_multi.npy"), y_train_multi)
    np.save(os.path.join(output_dir, "y_val_multi.npy"), y_val_multi)
    np.save(os.path.join(output_dir, "y_test_multi.npy"), y_test_multi)
    np.save(os.path.join(output_dir, "mutable_mask.npy"), mutable_mask)

    # Raw (unscaled) test rows keep the preprocessing transform benchmarkable
    # per-packet without re-reading the CSV.
    np.save(os.path.join(output_dir, "X_test_raw_numeric.npy"),
            df_test_raw[NUMERICAL_COLS].values.astype(np.float64))
    np.save(os.path.join(output_dir, "X_test_raw_categorical.npy"),
            df_test_raw[CATEGORICAL_COLS].values.astype(str))

    joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))
    joblib.dump(encoder, os.path.join(output_dir, "encoder.joblib"))
    joblib.dump(all_feature_names, os.path.join(output_dir, "feature_names.joblib"))

    meta = {
        "dataset": "NSL-KDD",
        "protocol": PREPROCESSING_PROTOCOL,
        "seed": int(seed),
        "val_size": float(val_size),
        "train_samples": int(X_train.shape[0]),
        "val_samples": int(X_val.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "features_total": int(X_train.shape[1]),
        "features_mutable": int(mutable_mask.sum()),
        "features_immutable": int((1 - mutable_mask).sum()),
        "scaler_fit_samples": int(len(df_train)),
        "train_attack_fraction": float(y_train_bin.mean()),
        "val_attack_fraction": float(y_val_bin.mean()),
        "test_attack_fraction": float(y_test_bin.mean()),
    }
    with open(os.path.join(output_dir, "preprocessing_meta.json"), "w") as f:
        json.dump(meta, f, indent=4)

    print("=" * 60)
    print("NSL-KDD Preprocessing Complete!")
    print(f"X_train {X_train.shape} | X_val {X_val.shape} | X_test {X_test.shape}")
    print(f"Total features: {len(all_feature_names)} "
          f"(Mutable: {int(mutable_mask.sum())}, Immutable: {int((1 - mutable_mask).sum())})")
    print(f"Attack fraction - train: {y_train_bin.mean():.3f}, val: {y_val_bin.mean():.3f}, "
          f"test: {y_test_bin.mean():.3f}")
    print("Scalers/encoders fitted on the train portion only (validation leakage removed).")
    print("Saved all processed tensors to:", output_dir)
    print("=" * 60)
    return meta


def load_processed(processed_dir: str):
    """Load the processed NSL-KDD arrays produced by `preprocess_nsl_kdd`."""
    names = {
        "X_train": "X_train.npy",
        "X_val": "X_val.npy",
        "X_test": "X_test.npy",
        "y_train": "y_train_bin.npy",
        "y_val": "y_val_bin.npy",
        "y_test": "y_test_bin.npy",
        "mutable_mask": "mutable_mask.npy",
    }
    data = {key: np.load(os.path.join(processed_dir, fname)) for key, fname in names.items()}
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess NSL-KDD with a leakage-free split")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/raw/nsl_kdd"))
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/processed/nsl_kdd"))
    preprocess_nsl_kdd(
        os.path.join(raw_dir, "KDDTrain+.txt"),
        os.path.join(raw_dir, "KDDTest+.txt"),
        out_dir,
        seed=args.seed,
    )
