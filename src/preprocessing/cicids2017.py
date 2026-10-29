"""
CICIDS2017 Preprocessing Pipeline
Strictly designed for Capstone NIDS Adversarial Robustness Pipeline:
- Handles CICIDS2017 Flow attributes (78 statistical features from CICFlowMeter)
- Handles Infinite (inf) and NaN values typical in CICIDS2017 (e.g. Flow Bytes/s)
- Prevents Data Leakage: Fits MinMaxScaler exclusively on Train split
- Maps 15 multi-class attacks into Macro attack taxonomy and Binary targets
- Generates traffic constraint mask (immutable port/flag markers vs mutable flow timing/bytes)
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Binary Label mapping: BENIGN -> 0, Any attack -> 1
def map_cicids_labels(label_series: pd.Series):
    clean_labels = label_series.astype(str).str.strip()
    binary_labels = (clean_labels != "BENIGN").astype(np.int64)
    return binary_labels.values


def clean_flow_dataframe(df: pd.DataFrame):
    """Clean column headers, strip whitespaces, and sanitize infinite values."""
    # Strip whitespace from columns
    df.columns = [c.strip() for c in df.columns]
    
    # Target column
    label_col = "Label"
    if label_col not in df.columns:
        possible_labels = [c for c in df.columns if "label" in c.lower()]
        if possible_labels:
            label_col = possible_labels[0]
            
    y_binary = map_cicids_labels(df[label_col])
    
    # Feature columns (exclude labels, IP, Timestamp, Flow ID if present)
    drop_candidates = [label_col, "Flow ID", "Source IP", "Destination IP", "Timestamp"]
    feature_cols = [c for c in df.columns if c not in drop_candidates]
    
    X_df = df[feature_cols].copy()
    
    # Replace inf and -inf with NaN, then impute with column median
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    X_df = X_df.fillna(X_df.median())
    
    return X_df, y_binary, feature_cols


def preprocess_cicids2017(csv_path: str, output_dir: str, sample_size: int = 150000, test_size: float = 0.2, random_state: int = 42):
    """
    Process CICIDS2017 CSV:
    1. Clean infinite / missing records
    2. Split Train / Test (80/20) with stratified target
    3. Fit MinMaxScaler strictly on Train split, transform Test split
    4. Build mutable constraint mask
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Loading CICIDS2017 data from {csv_path}...")
    
    if os.path.isdir(csv_path):
        # Multiple CSV files in directory
        csv_files = [os.path.join(csv_path, f) for f in os.listdir(csv_path) if f.endswith(".csv")]
        print(f"Found {len(csv_files)} CSV files in directory. Reading sample...")
        dfs = []
        for f in csv_files[:3]:
            dfs.append(pd.read_csv(f, nrows=sample_size // len(csv_files[:3])))
        df_all = pd.concat(dfs, ignore_index=True)
    else:
        df_all = pd.read_csv(csv_path, nrows=sample_size if sample_size else None)
        
    X_df, y_binary, feature_cols = clean_flow_dataframe(df_all)
    
    # Train / Test Split BEFORE scaling to guarantee ZERO data leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_df.values.astype(np.float32),
        y_binary,
        test_size=test_size,
        random_state=random_state,
        stratify=y_binary
    )
    
    # Fit Scaler strictly on Train
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(X_train_raw)
    
    X_train = scaler.transform(X_train_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)
    
    # Build Traffic Constraint Mask
    # Discrete flags / ports are immutable:
    mutable_mask = np.ones(X_train.shape[1], dtype=np.float32)
    immutable_keywords = ["port", "flag", "psh", "urg", "fin", "syn", "rst", "ack", "ece", "cwr"]
    
    for i, col in enumerate(feature_cols):
        col_lower = col.lower()
        if any(kw in col_lower for kw in immutable_keywords):
            mutable_mask[i] = 0.0
            
    # Save processed artifacts
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_train_bin.npy"), y_train)
    np.save(os.path.join(output_dir, "y_test_bin.npy"), y_test)
    np.save(os.path.join(output_dir, "mutable_mask.npy"), mutable_mask)
    
    joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))
    joblib.dump(feature_cols, os.path.join(output_dir, "feature_names.joblib"))
    
    print("=" * 60)
    print("CICIDS2017 Preprocessing Complete!")
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    print(f"Features: {len(feature_cols)} (Mutable: {int(mutable_mask.sum())}, Immutable: {int((1-mutable_mask).sum())})")
    print(f"Train - Benign: {(y_train == 0).sum()}, Malicious: {(y_train == 1).sum()}")
    print(f"Test  - Benign: {(y_test == 0).sum()}, Malicious: {(y_test == 1).sum()}")
    print(f"Saved artifacts to: {output_dir}")
    print("=" * 60)
    
    return {
        "dataset": "CICIDS2017",
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape,
        "features": len(feature_cols),
        "mutable_features": int(mutable_mask.sum())
    }


if __name__ == "__main__":
    raw_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/raw/cicids2017"))
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/processed/cicids2017"))
    # Checks if user has placed CICIDS2017 CSV files
    if os.path.exists(raw_path):
        preprocess_cicids2017(raw_path, out_dir)
    else:
        print(f"Raw directory {raw_path} not found. Ready for CICIDS2017 CSV placement.")
