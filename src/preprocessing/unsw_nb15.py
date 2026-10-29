"""
UNSW-NB15 Preprocessing Pipeline
Strictly designed for Capstone NIDS Adversarial Robustness Pipeline:
- Handles UNSW-NB15 feature structure: 43 flow/packet attributes
- Categorical columns: 'proto', 'service', 'state'
- Prevents Data Leakage: Fits OneHotEncoder & MinMaxScaler exclusively on Train split
- Maps attack categories into Macro classes & Binary targets
- Generates traffic constraint mask (immutable functional flags/protocols vs mutable statistical counters)
"""

import os
import urllib.request
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# Standard UNSW-NB15 feature subsets
CATEGORICAL_COLS = ["proto", "service", "state"]
DROP_COLS = ["id", "attack_cat", "label"]

ATTACK_CAT_MAP = {
    "normal": 0,
    "generic": 1,
    "exploits": 2,
    "fuzzers": 3,
    "dos": 4,
    "reconnaissance": 5,
    "analysis": 6,
    "backdoor": 7,
    "shellcode": 8,
    "worms": 9
}


def download_unsw_nb15(raw_dir: str):
    """Download UNSW-NB15 train and test sets if not already present."""
    os.makedirs(raw_dir, exist_ok=True)
    train_path = os.path.join(raw_dir, "UNSW_NB15_training-set.csv")
    test_path = os.path.join(raw_dir, "UNSW_NB15_testing-set.csv")
    
    # Official GitHub mirror for UNSW-NB15 benchmark splits
    train_url = "https://raw.githubusercontent.com/Anupam-dagar/UNSW-NB15-Dataset/master/UNSW_NB15_training-set.csv"
    test_url = "https://raw.githubusercontent.com/Anupam-dagar/UNSW-NB15-Dataset/master/UNSW_NB15_testing-set.csv"
    
    if not os.path.exists(train_path):
        print(f"Downloading UNSW-NB15 Train Split from {train_url}...")
        try:
            urllib.request.urlretrieve(train_url, train_path)
            print("Train split downloaded.")
        except Exception as e:
            print(f"Direct download failed: {e}. Please place files manually in {raw_dir}")
            
    if not os.path.exists(test_path):
        print(f"Downloading UNSW-NB15 Test Split from {test_url}...")
        try:
            urllib.request.urlretrieve(test_url, test_path)
            print("Test split downloaded.")
        except Exception as e:
            print(f"Direct download failed: {e}. Please place files manually in {raw_dir}")
            
    return train_path, test_path


def preprocess_unsw_nb15(train_path: str, test_path: str, output_dir: str):
    """
    Execute full preprocessing pipeline on UNSW-NB15 with zero data leakage:
    1. Clean / impute missing values
    2. Fit OneHotEncoder on Train categorical features, transform Train & Test
    3. Fit MinMaxScaler on Train numerical features, transform Train & Test
    4. Save preprocessed arrays, encoders, scalers, and constraint masks
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading UNSW-NB15 from:\n Train: {train_path}\n Test:  {test_path}")
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    # Strip whitespace from column names and string values
    df_train.columns = [c.strip().lower() for c in df_train.columns]
    df_test.columns = [c.strip().lower() for c in df_test.columns]
    
    for df in [df_train, df_test]:
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.lower()
        if "attack_cat" in df.columns:
            df["attack_cat"] = df["attack_cat"].astype(str).str.strip().str.lower()
            
    # Extract Targets
    y_train_bin = df_train["label"].values.astype(np.int64)
    y_test_bin = df_test["label"].values.astype(np.int64)
    
    y_train_multi = df_train["attack_cat"].map(lambda x: ATTACK_CAT_MAP.get(x, 0)).values.astype(np.int64)
    y_test_multi = df_test["attack_cat"].map(lambda x: ATTACK_CAT_MAP.get(x, 0)).values.astype(np.int64)
    
    # Identify numerical feature columns
    numerical_cols = [c for c in df_train.columns if c not in CATEGORICAL_COLS + DROP_COLS]
    
    # Impute missing or infinite numerical values
    for df in [df_train, df_test]:
        df[numerical_cols] = df[numerical_cols].replace([np.inf, -np.inf], np.nan)
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
        
    # Fit OneHotEncoder ONLY on Train
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(df_train[CATEGORICAL_COLS])
    
    cat_train = encoder.transform(df_train[CATEGORICAL_COLS])
    cat_test = encoder.transform(df_test[CATEGORICAL_COLS])
    cat_feature_names = encoder.get_feature_names_out(CATEGORICAL_COLS).tolist()
    
    # Fit MinMaxScaler ONLY on Train
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(df_train[numerical_cols])
    
    num_train = scaler.transform(df_train[numerical_cols])
    num_test = scaler.transform(df_test[numerical_cols])
    
    # Concatenate [Numerical, Categorical]
    X_train = np.hstack([num_train, cat_train]).astype(np.float32)
    X_test = np.hstack([num_test, cat_test]).astype(np.float32)
    all_features = numerical_cols + cat_feature_names
    
    # Generate Traffic Constraint Mask
    mutable_mask = np.ones(X_train.shape[1], dtype=np.float32)
    
    # Binary discrete indicator columns in numerical_cols that must not be perturbed:
    discrete_functional = ["is_sm_ips_ports", "is_ftp_login", "ct_ftp_cmd"]
    for col in discrete_functional:
        if col in all_features:
            idx = all_features.index(col)
            mutable_mask[idx] = 0.0
            
    # All One-Hot Categorical columns are immutable
    num_len = len(numerical_cols)
    mutable_mask[num_len:] = 0.0
    
    # Persist Processed Artifacts
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_train_bin.npy"), y_train_bin)
    np.save(os.path.join(output_dir, "y_test_bin.npy"), y_test_bin)
    np.save(os.path.join(output_dir, "y_train_multi.npy"), y_train_multi)
    np.save(os.path.join(output_dir, "y_test_multi.npy"), y_test_multi)
    np.save(os.path.join(output_dir, "mutable_mask.npy"), mutable_mask)
    
    joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))
    joblib.dump(encoder, os.path.join(output_dir, "encoder.joblib"))
    joblib.dump(all_features, os.path.join(output_dir, "feature_names.joblib"))
    
    print("=" * 60)
    print("UNSW-NB15 Preprocessing Complete!")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Total features: {len(all_features)} (Mutable: {int(mutable_mask.sum())}, Immutable: {int((1-mutable_mask).sum())})")
    print(f"Binary Train - Normal: {(y_train_bin == 0).sum()}, Attack: {(y_train_bin == 1).sum()}")
    print(f"Binary Test  - Normal: {(y_test_bin == 0).sum()}, Attack: {(y_test_bin == 1).sum()}")
    print(f"Saved processed files to: {output_dir}")
    print("=" * 60)
    
    return {
        "dataset": "UNSW-NB15",
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape,
        "features": len(all_features),
        "mutable_features": int(mutable_mask.sum())
    }


if __name__ == "__main__":
    raw_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/raw/unsw_nb15"))
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/processed/unsw_nb15"))
    tr_path, te_path = download_unsw_nb15(raw_dir)
    if os.path.exists(tr_path) and os.path.exists(te_path):
        preprocess_unsw_nb15(tr_path, te_path, out_dir)
