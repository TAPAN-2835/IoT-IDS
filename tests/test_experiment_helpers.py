import numpy as np
import pytest
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from experiments.b9_event_level import capture_blocks, sessions, unwrap_midnight
from experiments.common import gpu_stump_scan, jaccard, random_feature_draws, split_indices
from experiments.verify_claims import pattern_ids, stated
from src import config as cfg


def test_split_indices_reproduce_the_preprocessing_split():
    """Splitting row indices must give the same rows as splitting the data (verified_split relies on it)."""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 5000)
    X = rng.normal(size=(5000, 3))
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=cfg.VAL_RATIO + cfg.TEST_RATIO,
                                                random_state=cfg.RANDOM_SEED, stratify=y)
    _, X_te, _, _ = train_test_split(X_tmp, y_tmp, test_size=cfg.TEST_RATIO / (cfg.VAL_RATIO + cfg.TEST_RATIO),
                                     random_state=cfg.RANDOM_SEED, stratify=y_tmp)
    idx_tr, _, idx_te = split_indices(y)
    assert np.array_equal(X[idx_tr], X_tr) and np.array_equal(X[idx_te], X_te)


def test_gpu_stump_scan_matches_sklearn():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.integers(0, 5, 4000), rng.normal(size=4000), np.zeros(4000)]).astype(np.float32)
    y = ((X[:, 0] > 2) ^ (rng.random(4000) < 0.2)).astype(int)
    ours = gpu_stump_scan(torch.from_numpy(X[:3000]), y[:3000], torch.from_numpy(X[3000:]), y[3000:])
    sk = [balanced_accuracy_score(y[3000:], DecisionTreeClassifier(max_depth=1, random_state=42)
                                  .fit(X[:3000, [j]], y[:3000]).predict(X[3000:, [j]])) for j in range(3)]
    assert np.allclose(ours, sk)


def test_event_helpers():
    t = np.array([86_390.0, 86_399.0, 5.0, 10.0])  # crosses midnight
    assert np.allclose(unwrap_midnight(t), [86_390, 86_399, 86_405, 86_410])
    assert sessions(np.array([0.0, 10, 100, 101]), gap=60).tolist() == [0, 0, 1, 1]
    blocks = capture_blocks(np.array([0, 0, 1, 1, 1, 2]))
    assert [(int(c), s, e) for c, s, e in blocks] == [(0, 0, 2), (1, 2, 5), (2, 5, 6)]
    with pytest.raises(RuntimeError):
        capture_blocks(np.array([0, 1, 0]))  # a type in two blocks: order not preserved


def test_claim_precision_rule():
    assert stated(0.8584, "0.858") and not stated(0.8586, "0.858")
    assert stated(0.3191, "31.9%") and not stated(0.3196, "31.9%")
    assert stated(24.4, "24")


def test_pattern_ids_and_controls():
    tr, te = pattern_ids(torch.tensor([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]]), torch.tensor([[3.0, 4.0], [5.0, 6.0]]))
    assert tr[0] == tr[1] != tr[2] and te[0] == tr[2] and te[1] not in tr
    names = [f"f{i}" for i in range(10)]
    draws = random_feature_draws(names, exclude=["f0", "f1"], n_draws=5, k=3)
    assert draws == random_feature_draws(names, exclude=["f0", "f1"], n_draws=5, k=3)  # deterministic
    assert all(len(d) == 3 and not {"f0", "f1"} & set(d) for d in draws)
    assert jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
