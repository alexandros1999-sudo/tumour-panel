"""Read the pinned UCI archive without unpacking arbitrary file paths."""
import hashlib
import io
from pathlib import Path
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/401/gene+expression+cancer+rna+seq.zip"
SHA = "06bbb28393ed85b4365f461f20ad75996f2579af4a047945c038ec27386e3bfb"
ROOT = "TCGA-PANCAN-HiSeq-801x20531"
TYPES = ["BRCA", "COAD", "KIRC", "LUAD", "PRAD"]


def align(matrix, labels):
    for axis in (matrix.index, matrix.columns, labels.index):
        if axis.hasnans or not axis.is_unique:
            raise ValueError("Missing or duplicate identifiers")
    if set(matrix.index) != set(labels.index):
        raise ValueError("Expression and class identifiers differ")
    values = matrix.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or labels.isna().any():
        raise ValueError("Missing or infinite measurements")
    if matrix.duplicated().any():
        raise ValueError("Repeated expression profile. Investigate before splitting.")
    return values, labels.loc[matrix.index].to_numpy(dtype=str), matrix.columns.to_numpy(dtype=str)


def load(folder=Path("data")):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "uci.zip"
    if not path.exists():
        with urlopen(URL, timeout=240) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Unexpected UCI download")
        path.write_bytes(raw)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected cached input")
    with ZipFile(path) as z:
        source = io.BytesIO(z.read(ROOT + ".tar.gz"))
    with tarfile.open(fileobj=source, mode="r:gz") as tar:
        x = pd.read_csv(tar.extractfile(ROOT + "/data.csv"), index_col=0)
        y = pd.read_csv(tar.extractfile(ROOT + "/labels.csv"), index_col=0)["Class"]
    if x.shape != (801, 20531) or sorted(y.unique()) != TYPES:
        raise ValueError("Unexpected cohort layout")
    return align(x, y)


def partition(y, seed):
    pool, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=seed)
    train, calibration = train_test_split(pool, test_size=.2, stratify=y[pool], random_state=seed+1)
    return train, calibration, test
