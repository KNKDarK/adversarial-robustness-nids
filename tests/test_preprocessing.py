import json
import os

import joblib
import numpy as np

from src.preprocessing.nsl_kdd import (
    CATEGORICAL_COLS,
    NUMERICAL_COLS,
    add_labels,
    load_processed,
    load_raw_data,
    preprocess_nsl_kdd,
    split_raw_train,
)

SEED = 42
VAL_SIZE = 0.25


def _preprocess(tmp_path, synthetic_raw_nsl_kdd):
    train_path, test_path = synthetic_raw_nsl_kdd
    out_dir = tmp_path / "processed"
    meta = preprocess_nsl_kdd(str(train_path), str(test_path), str(out_dir),
                             seed=SEED, val_size=VAL_SIZE)
    return meta, out_dir


def test_shapes_and_no_missing_values(tmp_path, synthetic_raw_nsl_kdd):
    meta, out_dir = _preprocess(tmp_path, synthetic_raw_nsl_kdd)
    data = load_processed(str(out_dir))

    assert data["X_train"].shape[1] == 122
    assert data["X_val"].shape[1] == 122
    assert data["X_test"].shape[1] == 122
    assert data["X_train"].shape[0] + data["X_val"].shape[0] == 200
    assert data["X_test"].shape[0] == 100
    assert meta["features_total"] == 122
    assert meta["features_mutable"] + meta["features_immutable"] == 122

    for key in ("X_train", "X_val", "X_test"):
        assert not np.isnan(data[key]).any(), f"{key} contains NaNs"


def test_scaled_values_within_unit_interval(tmp_path, synthetic_raw_nsl_kdd):
    _, out_dir = _preprocess(tmp_path, synthetic_raw_nsl_kdd)
    data = load_processed(str(out_dir))
    for key in ("X_train", "X_val", "X_test"):
        assert data[key].min() >= 0.0
        assert data[key].max() <= 1.0


def test_transforms_fitted_on_train_portion_only(tmp_path, synthetic_raw_nsl_kdd):
    """The scaler must not see validation rows: the val split holds the global max."""
    train_path, _ = synthetic_raw_nsl_kdd
    _, out_dir = _preprocess(tmp_path, synthetic_raw_nsl_kdd)

    df_train_raw = add_labels(load_raw_data(str(train_path), str(train_path))[0])
    df_train, df_val = split_raw_train(df_train_raw, val_size=VAL_SIZE, seed=SEED)

    full = add_labels(load_raw_data(str(train_path), str(train_path))[0])
    from sklearn.preprocessing import MinMaxScaler

    scaler = joblib.load(os.path.join(out_dir, "scaler.joblib"))
    ref_train = MinMaxScaler().fit(df_train[NUMERICAL_COLS].values)
    ref_full = MinMaxScaler().fit(full[NUMERICAL_COLS].values)

    # The stored scaler reproduces a refit on the train portion exactly...
    assert np.allclose(ref_train.data_min_, scaler.data_min_)
    assert np.allclose(ref_train.data_max_, scaler.data_max_)

    # ...and is NOT the scaler that would have been fitted on the full KDDTrain+
    # file (i.e. the check is not vacuous: the held-out rows do move the statistics).
    assert not (np.allclose(ref_full.data_min_, scaler.data_min_)
                and np.allclose(ref_full.data_max_, scaler.data_max_))


def test_encoder_vocabulary_is_split_independent(tmp_path, synthetic_raw_nsl_kdd):
    _, out_dir = _preprocess(tmp_path, synthetic_raw_nsl_kdd)
    encoder = joblib.load(os.path.join(out_dir, "encoder.joblib"))
    assert list(encoder.categories_[CATEGORICAL_COLS.index("protocol_type")]) == ["icmp", "tcp", "udp"]
    assert len(encoder.categories_[CATEGORICAL_COLS.index("service")]) == 70
    assert len(encoder.categories_[CATEGORICAL_COLS.index("flag")]) == 11


def test_metadata_written(tmp_path, synthetic_raw_nsl_kdd):
    meta, out_dir = _preprocess(tmp_path, synthetic_raw_nsl_kdd)
    with open(os.path.join(out_dir, "preprocessing_meta.json")) as f:
        stored = json.load(f)
    assert stored["seed"] == SEED
    assert stored["train_samples"] + stored["val_samples"] == 200
    assert stored["scaler_fit_samples"] == stored["train_samples"]


def test_fast_preprocessor_matches_sklearn_transform(tmp_path, synthetic_raw_nsl_kdd):
    """The vectorised online path must reproduce the fitted sklearn transform exactly."""
    from src.preprocessing.nsl_kdd import FastPacketPreprocessor, transform_features

    train_path, _ = synthetic_raw_nsl_kdd
    _, out_dir = _preprocess(tmp_path, synthetic_raw_nsl_kdd)

    scaler = joblib.load(os.path.join(out_dir, "scaler.joblib"))
    encoder = joblib.load(os.path.join(out_dir, "encoder.joblib"))
    fast = FastPacketPreprocessor(scaler, encoder)

    df = add_labels(load_raw_data(str(train_path), str(train_path))[0])
    reference = transform_features(df, scaler, encoder)
    numeric = df[NUMERICAL_COLS].values.astype(np.float64)
    categorical = df[CATEGORICAL_COLS].values.astype(str)

    batch = fast.transform(numeric, categorical)
    assert batch.shape == reference.shape
    assert np.allclose(batch, reference, atol=1e-6)

    single = fast.transform(numeric[0], categorical[0])
    assert single.shape == (122,)
    assert np.allclose(single, reference[0], atol=1e-6)
