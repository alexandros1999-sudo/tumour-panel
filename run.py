"""Regenerate aggregate results from UCI dataset 401."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.neighbors import NearestCentroid
from threadpoolctl import threadpool_limits

from panel.dataset import load, partition, TYPES, SHA
from panel.model import fit, nested, choose, cutoff, stratified_draw
from panel.challenges import stability, shuffled_control, withheld_types

SEED = 42


def metrics(name, y, pred):
    return dict(model=name, correct=int((pred == y).sum()), accuracy=np.mean(pred == y),
                balanced_accuracy=balanced_accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"))


def analyse(out):
    out.mkdir(exist_ok=True, parents=True)

    def save(name, rows, index=False):
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=index, float_format="%.8g")

    x, y, genes = load()
    tr, cal, te = partition(y, SEED)
    train, labels = x[tr], y[tr]
    save("cohort", [dict(tumour=t, training=sum(labels == t), calibration=sum(y[cal] == t),
                         test=sum(y[te] == t)) for t in TYPES])
    print("Running nested cross-validation", flush=True)
    folds, jaccard = nested(train, labels, SEED)
    save("outer_folds", folds)
    choice, grid = choose(train, labels, SEED+100)
    save("tuning", grid)
    k, c = choice["k"], choice["C"]
    model = fit(train, labels, k, c)
    print("Locked panel", k, c, flush=True)
    freq = stability(train, labels, k, np.random.default_rng(300), 100)
    save("features", [dict(feature=genes[j], rank=i+1, selection_rate=freq[j])
                      for i, j in enumerate(model.indices)])
    save("stability", [dict(feature=genes[j], selection_rate=freq[j], final=j in model.indices)
                       for j in np.argsort(-freq, kind="stable") if freq[j] > 0])
    save("negative_control", shuffled_control(train, labels, SEED+200, 50))
    save("unseen", withheld_types(train, labels))

    # The validation labels above only informed training. Set the uncertainty threshold separately.
    classes = model.classifier.classes_
    cal_indices = np.searchsorted(classes, y[cal])
    q = cutoff(model.proba(x[cal]), cal_indices)
    test, actual = x[te], y[te]
    p = model.proba(test)
    pred = classes[p.argmax(axis=1)]
    included = 1 - p <= q
    covered = included[np.arange(len(te)), np.searchsorted(classes, actual)]
    sizes = included.sum(axis=1)
    majority = pd.Series(labels).mode().iat[0]
    baseline = NearestCentroid().fit(model.scaler.transform(train[:, model.indices]), labels)
    centre = baseline.predict(model.scaler.transform(test[:, model.indices]))
    wide = fit(train, labels, 250, .1).predict(test)
    save("comparison", [metrics("Majority", actual, np.repeat(majority, len(te))),
                        metrics("Nearest centroid", actual, centre),
                        metrics("Fixed 250", actual, wide),
                        metrics("Selected", actual, pred)])
    matrix = confusion_matrix(actual, pred, labels=classes)
    save("confusion", pd.DataFrame(matrix, index=pd.Index(classes, name="actual"), columns=classes), True)
    save("by_type", [dict(tumour=t, n=int((actual == t).sum()), correct=int(matrix[i,i]),
                          coverage=covered[actual == t].mean(), empty=int((sizes[actual == t] == 0).sum()))
                     for i, t in enumerate(classes)])
    # Compare predictions on the same stratified resamples of the held-out set.
    rng = np.random.default_rng(1000)
    boot = []
    for _ in range(2000):
        idx = stratified_draw(actual, rng)
        a = np.mean([np.mean(pred[idx][actual[idx] == t] == t) for t in classes])
        b = np.mean([np.mean(wide[idx][actual[idx] == t] == t) for t in classes])
        boot.append((a, a-b))
    bounds = np.quantile(boot, [.025, .975], axis=0)
    save("intervals", [dict(metric=name, low=bounds[0,i], high=bounds[1,i])
                       for i, name in enumerate(["balanced_accuracy", "selected_minus_250"])])
    summary = dict(seed=SEED, archive_sha256=SHA, samples=len(y), input_features=x.shape[1],
                   k=k, C=c, mean_jaccard=jaccard, outer_mean=float(np.mean([r["balanced_accuracy"] for r in folds])),
                   stable_count=int((freq[model.indices] >= .8).sum()), calibration_threshold=q,
                   coverage=float(covered.mean()), empty=int((sizes == 0).sum()),
                   single=int((sizes == 1).sum()), multiple=int((sizes > 1).sum()),
                   test_log_loss=log_loss(actual, p, labels=classes))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    with threadpool_limits(limits=1):
        analyse(parser.parse_args().out)
