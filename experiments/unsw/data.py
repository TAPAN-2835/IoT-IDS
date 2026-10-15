"""
experiments/unsw/data.py

Download, load and encode the official UNSW-NB15 train/test partition (B4).

The two partition CSVs are fetched one file at a time with kagglehub and stay in
its cache (outside the repo); they are only ever parsed with pandas. A single-file
kagglehub download can arrive as a one-member zip that keeps the .csv name, so
both forms are accepted.

Partitions are assigned by row count and label counts, not by file name: in the
mirror used here the file named "training-set" holds the 82,332-row partition and
"testing-set" the 175,341-row one, the reverse of the documented official split.

Host RAM is kept small: text columns are read as pandas categoricals, integer
columns are downcast exactly (same dtype in both files), floats stay float64 so
feature vectors can be compared exactly, and model matrices are float32.
"""
import hashlib
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

KAGGLE_REF = "mrwellsdavid/unsw-nb15"
FILES = ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv")
# Documented official partition (Moustafa & Slay): row and label counts (0 = normal, 1 = attack).
OFFICIAL = {"train": {"rows": 175_341, "labels": {0: 56_000, 1: 119_341}},
            "test": {"rows": 82_332, "labels": {0: 37_000, 1: 45_332}}}
TARGET = "label"
NOT_FEATURES = ["id", "attack_cat", TARGET]
CATEGORICAL = ["proto", "service", "state"]
TEXT_COLUMNS = CATEGORICAL + ["attack_cat"]


def download(ref: str = KAGGLE_REF) -> dict:
    """{file name: cached path}. kagglehub reuses its cache, so re-runs do not download again."""
    import kagglehub
    return {name: Path(kagglehub.dataset_download(ref, path=name)) for name in FILES}


@contextmanager
def _open_csv(path: Path):
    """Binary handle on the CSV bytes, whether the cached file is the CSV or a one-member zip."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            members = z.namelist()
            if len(members) != 1:
                raise RuntimeError(f"{path.name}: expected one CSV in the zip, found {members}")
            with z.open(members[0]) as fh:
                yield fh
    else:
        with open(path, "rb") as fh:
            yield fh


def _sha256(fh) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def _downcast_ints(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Exact in-place downcast of int64 columns to the smallest dtype that fits both frames."""
    for c in a.columns:
        if a[c].dtype == np.int64:
            lo, hi = min(a[c].min(), b[c].min()), max(a[c].max(), b[c].max())
            dtype = pd.to_numeric(pd.Series([lo, hi]), downcast="integer").dtype
            a[c], b[c] = a[c].astype(dtype), b[c].astype(dtype)


def load_partition(paths: dict):
    """(train, test, info): data frames of the official partition plus per-file provenance."""
    frames, info = {}, {}
    role_of_rows = {spec["rows"]: role for role, spec in OFFICIAL.items()}
    for name, path in paths.items():
        with _open_csv(path) as fh:
            df = pd.read_csv(fh, dtype={c: "category" for c in TEXT_COLUMNS})
        with _open_csv(path) as fh:
            csv_sha = _sha256(fh)
        with open(path, "rb") as fh:
            file_sha = _sha256(fh)
        role = role_of_rows.get(len(df))
        if role is None or role in frames:
            raise RuntimeError(f"{name} has {len(df)} rows; expected one file of each of "
                               f"{sorted(role_of_rows)} rows.")
        labels = {int(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()}
        if labels != OFFICIAL[role]["labels"]:
            raise RuntimeError(f"{name} label counts {labels} differ from the official {role} partition.")
        frames[role] = df
        info[role] = {"file": name, "rows": len(df), "label_counts": labels,
                      "attack_cat_counts": {str(k): int(v) for k, v in df["attack_cat"].value_counts().items()},
                      "sha256_csv": csv_sha, "sha256_cached_file": file_sha,
                      "cached_as_zip": zipfile.is_zipfile(path),
                      "kaggle_version": path.parent.name if path.parent.parent.name == "versions" else None}
    train, test = frames.pop("train"), frames.pop("test")
    if list(train.columns) != list(test.columns):
        raise RuntimeError("Training and testing files have different columns.")
    _downcast_ints(train, test)
    info["file_names_match_roles"] = info["train"]["file"] == "UNSW_NB15_training-set.csv"
    return train, test, info


def feature_columns(df: pd.DataFrame) -> list:
    """The 42 raw features: everything except id, attack_cat and label."""
    return [c for c in df.columns if c not in NOT_FEATURES]


class Encoder:
    """Encodings fitted on the training file only.

    ordinal(): float32 matrix with one column per raw feature (file order); proto/service/
        state become the index of the category in the sorted training categories, and a
        test category never seen in training becomes NaN (XGBoost: missing). Used by XGBoost.
    onehot(): sparse 0/1 indicators of one categorical feature (unseen -> all zeros). Used
        by the stump scan so a stump can pick one category vs the rest.
    tree_matrix(): sparse numeric columns + all indicator columns, for the depth-3 tree.
    """

    def __init__(self, train: pd.DataFrame):
        self.raw_features = feature_columns(train)
        self.numeric = [c for c in self.raw_features if c not in CATEGORICAL]
        self.categories = {c: sorted(train[c].astype(str).unique()) for c in CATEGORICAL}
        self.tree_columns = self.numeric + [f"{c}={v}" for c in CATEGORICAL for v in self.categories[c]]

    def _codes(self, df, c) -> np.ndarray:
        return pd.Categorical(df[c].astype(str), categories=self.categories[c]).codes.astype(np.int64)

    def ordinal(self, df: pd.DataFrame):
        """(float32 matrix, {categorical: rows with a category unseen in training})."""
        X = np.empty((len(df), len(self.raw_features)), dtype=np.float32)
        unseen = {}
        for j, c in enumerate(self.raw_features):
            if c in CATEGORICAL:
                codes = self._codes(df, c)
                X[:, j] = np.where(codes >= 0, codes, np.nan)
                unseen[c] = int((codes < 0).sum())
            else:
                X[:, j] = df[c].to_numpy(dtype=np.float32)
        return X, unseen

    def onehot(self, df: pd.DataFrame, c: str) -> sp.csc_matrix:
        codes = self._codes(df, c)
        rows = np.flatnonzero(codes >= 0)
        return sp.csc_matrix((np.ones(len(rows), dtype=np.float32), (rows, codes[rows])),
                             shape=(len(df), len(self.categories[c])))

    def tree_matrix(self, df: pd.DataFrame, X_ordinal: np.ndarray) -> sp.csc_matrix:
        num_idx = [self.raw_features.index(c) for c in self.numeric]
        return sp.hstack([sp.csc_matrix(X_ordinal[:, num_idx])] +
                         [self.onehot(df, c) for c in CATEGORICAL], format="csc", dtype=np.float32)
