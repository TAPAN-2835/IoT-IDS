import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import config as cfg
from src.training import load_processed_data


@pytest.fixture
def processed_dir(tmp_path, monkeypatch):
    """A tiny data/processed/ with 3 features and a binary target."""
    rng = np.random.default_rng(0)
    names = ["num__a", "num__b", "cat__c_x"]
    for split, n in (("train", 40), ("val", 10), ("test", 10)):
        pd.DataFrame(rng.normal(size=(n, 3)).astype(np.float32), columns=names).to_parquet(tmp_path / f"X_{split}.parquet")
        pd.Series(rng.integers(0, 2, n), name="Attack_label").to_frame().to_parquet(tmp_path / f"y_{split}.parquet")
    meta = {"target_col": "Attack_label", "feature_policy": "test", "n_features": 3, "feature_names": names,
            "fingerprint": "abc", "label_mapping": {"0": "0", "1": "1"}, "canonicalize_numeric_tokens": True}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(cfg, "PROCESSED_DATA_DIR", tmp_path)
    return tmp_path, meta


def test_numpy_and_device_paths_match(processed_dir):
    path, _ = processed_dir
    arrays, meta = load_processed_data("Attack_label")
    tensors, _ = load_processed_data("Attack_label", device="cpu")
    expected = pd.read_parquet(path / "X_train.parquet").to_numpy()
    assert arrays["X_train"].dtype == np.float32 and np.array_equal(arrays["X_train"], expected)
    assert isinstance(tensors["X_train"], torch.Tensor) and np.array_equal(tensors["X_train"].numpy(), expected)
    assert arrays["y_test"].ndim == 1 and np.array_equal(arrays["y_test"], tensors["y_test"])
    assert meta["fingerprint"] == "abc"


def test_feature_count_guard(processed_dir):
    path, meta = processed_dir
    (path / "metadata.json").write_text(json.dumps({**meta, "n_features": 4}))
    with pytest.raises(RuntimeError, match="does not match the parquet files"):
        load_processed_data("Attack_label")


def test_target_guard(processed_dir):
    with pytest.raises(RuntimeError, match="was requested"):
        load_processed_data("Attack_type")


def test_missing_metadata_is_an_error(processed_dir):
    path, _ = processed_dir
    (path / "metadata.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_processed_data("Attack_label")
