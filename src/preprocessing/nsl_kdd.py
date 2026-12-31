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
import torch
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


# ---------------------------------------------------------------------------
# Packet-realisability model
# ---------------------------------------------------------------------------
# Scaled feature values are not automatically values a packet can actually carry.
# Byte/count fields are integers in raw units; rate fields live in [0, 1]; binary
# flags are 0/1. `RealisabilityProjection` maps a scaled feature vector onto that
# set, so a perturbation corresponds to a feature vector some packet could carry
# (not yet a padded/checksummed packet, but no longer an arbitrary real number).
INTEGER_FIELDS = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "count", "srv_count",
    "dst_host_count", "dst_host_srv_count",
]
RATE_FIELDS = [
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
BINARY_FIELDS = ["land", "logged_in", "root_shell", "su_attempted", "is_host_login", "is_guest_login"]

FIELD_INT = "int"
FIELD_RATE = "rate"
FIELD_BINARY = "binary"
FIELD_ONEHOT = "onehot"


def build_field_kinds(feature_names) -> np.ndarray:
    """Per-feature value domain: integer count, rate in [0,1], binary flag or one-hot."""
    kinds = np.array(
        [FIELD_INT if f in INTEGER_FIELDS else
         FIELD_RATE if f in RATE_FIELDS else
         FIELD_BINARY if f in BINARY_FIELDS else
         FIELD_ONEHOT for f in feature_names],
        dtype="<U8",
    )
    return kinds


class RealisabilityProjection:
    """
    Project scaled features onto packet-valid field values.

    - integer fields: invert the scaler, round to the nearest non-negative integer,
      re-apply the scaler;
    - rate fields: clip to [0, 1];
    - everything else is left to the caller's traffic-constraint projection
      (immutable features are restored to their clean values there).
    """

    def __init__(self, feature_names, mutable_mask, scaler):
        self.feature_names = list(feature_names)
        self.kinds = build_field_kinds(self.feature_names)
        self.mutable_mask = np.asarray(mutable_mask)
        num = len(NUMERICAL_COLS)
        self.min_ = np.asarray(scaler.data_min_, dtype=np.float64)
        self.range_ = np.asarray(scaler.data_max_, dtype=np.float64) - self.min_
        self.max_ = self.min_ + self.range_
        self.range_safe_ = np.where(self.range_ > 0, self.range_, 1.0)

        int_idx = np.where((self.kinds[:num] == FIELD_INT))[0]
        rate_idx = np.where((self.kinds[:num] == FIELD_RATE))[0]
        self.int_idx = int_idx[self.mutable_mask[int_idx] == 1]
        self.rate_idx = rate_idx[self.mutable_mask[rate_idx] == 1]
        # Integer domain per field: [ceil(min), floor(max)] in raw units. For real
        # NSL-KDD count fields the fitted min/max are already integers, so this is
        # the identity; the ceil/floor keeps the projection exact for any scaler.
        self.int_lo = np.ceil(self.min_[self.int_idx])
        self.int_hi = np.maximum(self.int_lo, np.floor(self.max_[self.int_idx]))
        self._tables = {}

    def decode_numeric(self, x: np.ndarray) -> np.ndarray:
        """
        Invert the scaler for the numeric block, returning raw field values.

        This is the bridge between the 122-dimensional attack space and the KDD record
        fields: `decode_numeric(adv)[:, i]` is the value field `i` would carry if the
        perturbation were written back into a raw `KDDTest+`-style record. It does not
        serialise packets (protocol/service/flag one-hots are handled by the encoder),
        but it makes the realisability claim checkable.
        """
        num = len(self.min_)
        cols = np.asarray(x, dtype=np.float64)[:, :num]
        return cols * self.range_ + self.min_

    def project_np(self, x: np.ndarray) -> np.ndarray:
        out = np.array(x, dtype=np.float64, copy=True)
        if len(self.int_idx):
            raw = self.min_[self.int_idx] + out[:, self.int_idx] * self.range_[self.int_idx]
            raw = np.clip(np.round(raw), self.int_lo, self.int_hi)
            out[:, self.int_idx] = (raw - self.min_[self.int_idx]) / self.range_safe_[self.int_idx]
        if len(self.rate_idx):
            out[:, self.rate_idx] = np.clip(out[:, self.rate_idx], 0.0, 1.0)
        # Rounding can push a value one raw unit above the fitted maximum; the
        # feature domain stays [0, 1] (clamping is exact for integer fields, whose
        # fitted maximum is itself an integer count).
        return np.clip(out, 0.0, 1.0)

    def torch_project(self, x):
        """Tensor version of `project_np` (tables cached per device)."""
        key = str(x.device)
        if key not in self._tables:
            self._tables[key] = self.torch_tables(x.device)
        return self._project_torch_with(x, *self._tables[key])

    def _project_torch_with(self, x, min_t, range_t, range_safe_t, int_idx_t, rate_idx_t,
                           int_lo_t, int_hi_t):
        """Tensor version; tensors are precomputed by `torch_tables(device)`."""
        out = x
        if int_idx_t.numel():
            raw = min_t[int_idx_t] + out[:, int_idx_t] * range_t[int_idx_t]
            raw = torch.clamp(torch.round(raw), min=int_lo_t, max=int_hi_t)
            out = out.clone()
            out[:, int_idx_t] = (raw - min_t[int_idx_t]) / range_safe_t[int_idx_t]
        if rate_idx_t.numel():
            out = out.clone()
            out[:, rate_idx_t] = torch.clamp(out[:, rate_idx_t], 0.0, 1.0)
        return torch.clamp(out, 0.0, 1.0)

    def torch_tables(self, device):
        min_t = torch.as_tensor(self.min_, dtype=torch.float32, device=device)
        range_t = torch.as_tensor(self.range_, dtype=torch.float32, device=device)
        range_safe_t = torch.as_tensor(self.range_safe_, dtype=torch.float32, device=device)
        int_idx_t = torch.as_tensor(self.int_idx, dtype=torch.long, device=device)
        rate_idx_t = torch.as_tensor(self.rate_idx, dtype=torch.long, device=device)
        int_lo_t = torch.as_tensor(self.int_lo, dtype=torch.float32, device=device)
        int_hi_t = torch.as_tensor(self.int_hi, dtype=torch.float32, device=device)
        return min_t, range_t, range_safe_t, int_idx_t, rate_idx_t, int_lo_t, int_hi_t

    def integer_violations(self, x: np.ndarray, atol: float = 1e-4) -> int:
        """
        Number of integer-field entries that are not integers in raw units.

        The test is done in scaled units (tolerance `atol` of a feature range) to stay
        meaningful for float32 arrays and for fields whose raw range is ~1e9.
        """
        if not len(self.int_idx):
            return 0
        x = np.asarray(x, dtype=np.float64)[:, self.int_idx]
        raw = self.min_[self.int_idx] + x * self.range_safe_[self.int_idx]
        # Relative tolerance: `atol` of a raw feature range.
        frac = np.abs(raw - np.round(raw)) / self.range_safe_[self.int_idx]
        return int(np.sum(frac > atol))


class FastPacketPreprocessor:
    """
    Vectorised, dependency-light equivalent of `transform_features` for online use.

    `transform_features` calls scikit-learn per packet, whose per-call validation
    overhead dominates an inline NIDS budget. This class precomputes the scaler
    statistics and the one-hot category lookup once and reproduces the exact same
    output (verified in tests/test_preprocessing.py).
    """

    def __init__(self, scaler, encoder):
        self.min_ = np.asarray(scaler.data_min_, dtype=np.float64)
        self.range_ = np.asarray(scaler.data_max_, dtype=np.float64) - self.min_
        self.range_safe_ = np.where(self.range_ > 0, self.range_, 1.0)
        self.categories = [list(c) for c in encoder.categories_]
        self.lookup = [{value: i for i, value in enumerate(cats)} for cats in self.categories]
        sizes = [len(c) for c in self.categories]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
        self.n_numeric = len(self.min_)
        self.n_features = self.n_numeric + int(np.sum(sizes))

    def transform(self, numeric: np.ndarray, categorical: np.ndarray) -> np.ndarray:
        numeric = np.asarray(numeric, dtype=np.float64)
        single = numeric.ndim == 1
        if single:
            numeric = numeric.reshape(1, -1)
            categorical = np.asarray(categorical).reshape(1, -1)
        scaled = np.clip((numeric - self.min_) / self.range_safe_, 0.0, 1.0)
        onehot = np.zeros((len(numeric), self.n_features - self.n_numeric), dtype=np.float64)
        for col, (lookup, offset) in enumerate(zip(self.lookup, self.offsets)):
            for row, value in enumerate(categorical[:, col]):
                idx = lookup.get(str(value))
                if idx is not None:
                    onehot[row, offset + idx] = 1.0
        out = np.hstack([scaled, onehot]).astype(np.float32)
        return out[0] if single else out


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
    field_kinds = build_field_kinds(all_feature_names)
    np.save(os.path.join(output_dir, "field_kinds.npy"), field_kinds)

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
        "integer_fields": int(np.sum(field_kinds == FIELD_INT)),
        "rate_fields": int(np.sum(field_kinds == FIELD_RATE)),
        "binary_fields": int(np.sum(field_kinds == FIELD_BINARY)),
        "onehot_fields": int(np.sum(field_kinds == FIELD_ONEHOT)),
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
        "field_kinds": "field_kinds.npy",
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
