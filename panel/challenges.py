"""Negative control, selection stability and deliberately unseen tumour types."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from .model import fit, rank_features, stratified_draw


def stability(x, y, k, rng, repeats):
    counts = np.zeros(x.shape[1], dtype=int)
    for _ in range(repeats):
        idx = stratified_draw(y, rng)
        counts[rank_features(x[idx], y[idx])[:k]] += 1
    return counts / repeats


def shuffled_control(x, y, seed, repeats):
    """Fixed 50-feature control. Refit ranking and scaling for every label shuffle."""
    rng = np.random.default_rng(seed)
    tr, va = train_test_split(np.arange(len(y)), stratify=y, random_state=seed, test_size=.25)
    train, valid = x[tr], x[va]
    scores = []
    for i in range(repeats + 1):
        labels = y[tr] if i == 0 else rng.permutation(y[tr])
        pred = fit(train, labels, 50, .1).predict(valid)
        scores.append(dict(run=i, shuffled=i > 0, score=balanced_accuracy_score(y[va], pred)))
    return scores


def withheld_types(x, y):
    """Stress test using development records only. The withheld label cannot be predicted."""
    rows = []
    for label in np.unique(y):
        keep = y != label
        model = fit(x[keep], y[keep], 50, .1)
        probs = model.proba(x[~keep])
        winner = model.classifier.classes_[probs.argmax(axis=1)]
        values, counts = np.unique(winner, return_counts=True)
        rows.append(dict(withheld=label, n=len(probs), common_prediction=values[counts.argmax()],
                         assigned_to_common=counts.max(), median_max_probability=np.median(probs.max(axis=1)),
                         over_90=int((probs.max(axis=1) >= .9).sum())))
    return rows


def leakage_demo(x, y, seed, repeats):
    """Deliberately invalid comparator on permuted development labels only."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(repeats):
        fake = rng.permutation(y)
        tr, va = train_test_split(np.arange(len(fake)), stratify=fake, random_state=seed+i, test_size=.25)
        train = x[tr]
        valid = x[va]
        clean = fit(train, fake[tr], 50, .1)
        # Intentional mistake for teaching: validation labels influence the feature list.
        contaminated = fit(train, fake[tr], 50, .1, ranking=rank_features(x, fake))
        rows.append(dict(repeat=i+1, clean=balanced_accuracy_score(fake[va], clean.predict(valid)),
                         leaked=balanced_accuracy_score(fake[va], contaminated.predict(valid))))
    return rows
