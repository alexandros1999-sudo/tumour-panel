"""Fit transformations exclusively on each training subset."""
from dataclasses import dataclass
from itertools import combinations
from math import ceil

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SIZES = (10, 25, 50, 100, 250)
PENALTIES = (.1, 1.0)


def rank_features(x, y):
    """One-way ANOVA ranking. Leave flat columns out and break ties by column order."""
    mean = x.mean(axis=0)
    within = np.zeros(x.shape[1])
    between = np.zeros_like(within)
    labels = np.unique(y)
    for label in labels:
        block = x[y == label]
        centre = block.mean(axis=0)
        between += len(block) * (centre - mean)**2
        block -= centre
        within += np.einsum("ij,ij->j", block, block)
    valid = (within + between) > 1e-10
    ratio = between / np.maximum(within, 1e-15)
    order = np.argsort(-ratio, kind="stable")
    return order[valid[order]]


@dataclass
class Panel:
    indices: np.ndarray
    scaler: StandardScaler
    classifier: LogisticRegression

    def proba(self, x):
        return self.classifier.predict_proba(self.scaler.transform(x[:, self.indices]))

    def predict(self, x):
        return self.classifier.classes_[self.proba(x).argmax(axis=1)]


def fit(x, y, k, c, ranking=None):
    ranked = rank_features(x, y) if ranking is None else ranking
    if len(ranked) < k:
        raise ValueError("Not enough variable columns")
    cols = ranked[:k]
    scaler = StandardScaler()
    z = scaler.fit_transform(x[:, cols])
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=1500, tol=1e-6).fit(z, y)
    return Panel(cols, scaler, model)


def choose(x, y, seed):
    """Prefer the smallest panel within one standard error of the best inner mean."""
    folds = StratifiedKFold(3, shuffle=True, random_state=seed)
    scores = {(k, c): [] for k in SIZES for c in PENALTIES}
    for tr, va in folds.split(x, y):
        train = x[tr]
        ranking = rank_features(train, y[tr])
        valid = x[va]
        for k, c in scores:
            fitted = fit(train, y[tr], k, c, ranking)
            scores[k, c].append(balanced_accuracy_score(y[va], fitted.predict(valid)))
    grid = [dict(k=k, C=c, mean=np.mean(v), se=np.std(v, ddof=1)/np.sqrt(len(v)))
            for (k, c), v in scores.items()]
    best = max(grid, key=lambda row: row["mean"])
    eligible = [p for p in grid if p["mean"] >= best["mean"] - best["se"]]
    selected = min(eligible, key=lambda p: (p["k"], -p["mean"], p["C"]))
    return selected, grid


def nested(x, y, seed):
    outer = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows, sets = [], []
    for i, (tr, va) in enumerate(outer.split(x, y), start=1):
        train = x[tr]
        params, _ = choose(train, y[tr], seed + i)
        fitted = fit(train, y[tr], params["k"], params["C"])
        score = balanced_accuracy_score(y[va], fitted.predict(x[va]))
        sets.append(set(fitted.indices))
        rows.append(dict(fold=i, train_n=len(tr), validation_n=len(va),
                         k=params["k"], C=params["C"], balanced_accuracy=score))
    overlap = [len(a & b)/len(a | b) for a, b in combinations(sets, 2)]
    return rows, float(np.mean(overlap))


def cutoff(probabilities, truth_index, alpha=.1):
    """Finite-sample split conformal threshold for 1 - P(true label)."""
    n = len(truth_index)
    if not 0 < alpha < 1 or n == 0:
        raise ValueError("Invalid alpha or empty calibration set")
    rank = ceil((n + 1) * (1-alpha))
    scores = 1 - probabilities[np.arange(n), truth_index]
    return 1.0 if rank > n else float(np.sort(scores)[rank-1])


def stratified_draw(y, rng):
    return np.concatenate([rng.choice(idx, len(idx), replace=True)
                           for cls in np.unique(y) for idx in [np.flatnonzero(y == cls)]])
