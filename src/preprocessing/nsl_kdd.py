"""
NSL-KDD Preprocessing Pipeline
Strictly designed to prevent data leakage:
- Fits OneHotEncoder & MinMaxScaler ONLY on the training split.
- Transforms the test split using the fitted encoders/scalers.
- Maps 39+ individual attack classes into 5 macro-classes (Normal, DoS, Probe, R2L, U2R)
  as well as binary classification (Normal: 0, Attack: 1).
- Generates traffic constraint masks (immutable features like protocol, service, flags vs mutable statistical features).
"""

import os
import joblib
import numpy as np
import pandas as pd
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


def preprocess_nsl_kdd(train_path: str, test_path: str, output_dir: str):
    """
    Execute full preprocessing pipeline on NSL-KDD:
    1. Clean / strip label names
    2. Fit OneHotEncoder on Train categorical features, transform Train and Test
    3. Fit MinMaxScaler on Train numerical features, transform Train and Test
    4. Save preprocessed arrays, encoders, scalers, and constraint masks
    """
    os.makedirs(output_dir, exist_ok=True)
    df_train, df_test = load_raw_data(train_path, test_path)
    
    # 1. Clean labels and map to 5-class and binary
    for df in [df_train, df_test]:
        df["label_clean"] = df["label"].astype(str).str.lower().str.strip()
        df["attack_class"] = df["label_clean"].map(lambda x: ATTACK_MAP.get(x, "Unknown"))
        df["binary_label"] = (df["attack_class"] != "Normal").astype(int)
        df["multi_label"] = df["attack_class"].map(lambda x: CLASS_TO_IDX.get(x, -1))
    
    # 2. Categorical Encoding (Fit ONLY on Train)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(df_train[CATEGORICAL_COLS])
    
    encoded_train = encoder.transform(df_train[CATEGORICAL_COLS])
    encoded_test = encoder.transform(df_test[CATEGORICAL_COLS])
    encoded_feature_names = encoder.get_feature_names_out(CATEGORICAL_COLS).tolist()
    
    # 3. Numerical Scaling (Fit ONLY on Train)
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(df_train[NUMERICAL_COLS])
    
    scaled_train = scaler.transform(df_train[NUMERICAL_COLS])
    scaled_test = scaler.transform(df_test[NUMERICAL_COLS])
    
    # 4. Concatenate Features: [scaled_numerical, one_hot_categorical]
    X_train = np.hstack([scaled_train, encoded_train]).astype(np.float32)
    X_test = np.hstack([scaled_test, encoded_test]).astype(np.float32)
    
    all_feature_names = NUMERICAL_COLS + encoded_feature_names
    
    # 5. Extract Targets
    y_train_bin = df_train["binary_label"].values.astype(np.int64)
    y_test_bin = df_test["binary_label"].values.astype(np.int64)
    
    y_train_multi = df_train["multi_label"].values.astype(np.int64)
    y_test_multi = df_test["multi_label"].values.astype(np.int64)
    
    # 6. Build Traffic Constraints Mask for Adversarial Generation (Step 3)
    # 1 indicates feature is mutable (can be perturbed by adversarial attacks)
    # 0 indicates feature is immutable / functional (binary flags, protocol, service)
    # preserving traffic validity!
    mutable_mask = np.ones(X_train.shape[1], dtype=np.float32)
    
    # Discrete functional features in numerical cols: 'land', 'logged_in', 'root_shell', 'su_attempted', 'is_host_login', 'is_guest_login'
    discrete_functional = ["land", "logged_in", "root_shell", "su_attempted", "is_host_login", "is_guest_login"]
    for col in discrete_functional:
        if col in all_feature_names:
            idx = all_feature_names.index(col)
            mutable_mask[idx] = 0.0
            
    # All One-Hot encoded categorical features are immutable during continuous gradient perturbation
    num_num = len(NUMERICAL_COLS)
    mutable_mask[num_num:] = 0.0
    
    # 7. Persist Processed Data & Artifacts
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_train_bin.npy"), y_train_bin)
    np.save(os.path.join(output_dir, "y_test_bin.npy"), y_test_bin)
    np.save(os.path.join(output_dir, "y_train_multi.npy"), y_train_multi)
    np.save(os.path.join(output_dir, "y_test_multi.npy"), y_test_multi)
    np.save(os.path.join(output_dir, "mutable_mask.npy"), mutable_mask)
    
    joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))
    joblib.dump(encoder, os.path.join(output_dir, "encoder.joblib"))
    joblib.dump(all_feature_names, os.path.join(output_dir, "feature_names.joblib"))
    
    print("=" * 60)
    print("NSL-KDD Preprocessing Complete!")
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    print(f"Total features: {len(all_feature_names)} (Mutable: {int(mutable_mask.sum())}, Immutable: {int((1-mutable_mask).sum())})")
    print(f"Binary Train - Normal: {(y_train_bin == 0).sum()}, Attack: {(y_train_bin == 1).sum()}")
    print(f"Binary Test  - Normal: {(y_test_bin == 0).sum()}, Attack: {(y_test_bin == 1).sum()}")
    print("Saved all processed tensors to:", output_dir)
    print("=" * 60)
    
    return {
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape,
        "features": len(all_feature_names),
        "mutable_features": int(mutable_mask.sum())
    }


if __name__ == "__main__":
    raw_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/raw/nsl_kdd"))
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/processed/nsl_kdd"))
    train_file = os.path.join(raw_dir, "KDDTrain+.txt")
    test_file = os.path.join(raw_dir, "KDDTest+.txt")
    
    preprocess_nsl_kdd(train_file, test_file, out_dir)
