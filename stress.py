"""Run additional experiments on development samples only."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from panel.challenges import leakage_demo
from panel.dataset import load, partition
from panel.model import fit
from run import SEED


def stress(out):
    x, y, _ = load()
    idx, _, _ = partition(y, SEED)
    x, y = x[idx], y[idx]
    experiments = pd.DataFrame(leakage_demo(x, y, 87, 30))
    print(experiments.mean())
    experiments.to_csv(out / "leakage.csv", index=False, float_format="%.8g")
    # Compare rates of high-confidence predictions in known versus unseen types
    # with separate within-class validation samples for the known group.
    rows = []
    for label in np.unique(y):
        tr, va = train_test_split(np.flatnonzero(y != label), test_size=.25, stratify=y[y != label],
                                  random_state=91)
        model = fit(x[tr], y[tr], 50, .1)
        known = model.proba(x[va])
        unknown = model.proba(x[y == label])
        correct = model.classifier.classes_[known.argmax(axis=1)] == y[va]
        for threshold in range(50, 101):
            retained = known.max(axis=1) >= threshold/100
            accepted = unknown.max(axis=1) >= threshold/100
            rows.append(dict(withheld=label, threshold=threshold, known_n=len(known),
                             known_retained=retained.sum(), known_correct=correct[retained].sum(),
                             unknown_n=len(unknown), unknown_accepted=accepted.sum()))
    pd.DataFrame(rows).to_csv(out / "thresholds.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        stress(Path("results"))
