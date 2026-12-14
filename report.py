"""Build an overview figure and interactive threshold explorer from aggregate tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results")
INK, TEAL, RUST, GREY = "#15314b", "#00796b", "#b94a2b", "#50657a"


def overview():
    confusion = pd.read_csv(OUT / "confusion.csv", index_col=0)
    unseen = pd.read_csv(OUT / "unseen.csv")
    features = pd.read_csv(OUT / "features.csv")
    leak = pd.read_csv(OUT / "leakage.csv")
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "tumour",
                         "text.color": INK, "axes.labelcolor": GREY,
                         "xtick.color": GREY, "ytick.color": GREY})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    fig.subplots_adjust(top=.81, left=.09, right=.96, bottom=.115, hspace=.62, wspace=.36)
    fig.text(.045, .936, "Tumour classification under stress", fontsize=23, weight="bold")
    fig.text(.045, .884, "RNA-seq   /   UCI PANCAN   /   Five tumour types   /   801 samples", fontsize=13, color=GREY)
    a, b, c, d = axes.ravel()
    a.set_title("A    Held-out samples by predicted class", loc="left", pad=12, weight="bold")
    a.imshow(confusion.div(confusion.sum(axis=1), axis=0), cmap="Blues", aspect="auto", vmin=0, vmax=1)
    a.set_xticks(range(5), confusion.columns)
    a.set_yticks(range(5), confusion.index)
    a.set_ylabel("True class")
    for i in range(5):
        for j in range(5):
            n = confusion.iloc[i, j]
            a.text(j, i, str(n) if n else "·", color="white" if i == j else RUST if n else "#8396a7",
                   weight="bold", ha="center", va="center", size=12)
    b.set_title("B    Confident errors when a class is absent", loc="left", pad=12, weight="bold")
    b.barh(unseen.withheld, unseen.over_90 / unseen.n * 100, color=RUST, height=.55)
    for i, row in unseen.iterrows():
        b.text(row.over_90 / row.n * 100 + 2, i, f"{row.over_90} / {row.n}", va="center", size=10)
    b.invert_yaxis()
    b.set_xlim(0, 100)
    b.set_xlabel("Withheld samples scoring at least 90% (%)")
    c.set_title("C    How often did each feature return?", loc="left", pad=12, weight="bold")
    c.bar(features["rank"], 100*features.selection_rate,
          color=np.where(features.selection_rate >= .8, TEAL, "#aec4ce"))
    c.axhline(80, color=INK, lw=1, linestyle="--")
    c.set(ylim=(0,105), ylabel="Selection rate (%)", xlabel="Rank in the final panel", xticks=[1,5,10,15,20,25])
    d.set_title("D    Random labels reveal data leakage", loc="left", pad=12, weight="bold")
    for col, color, name in [("clean", TEAL, "Training only"), ("leaked", RUST, "Leaked labels")]:
        d.scatter(leak["repeat"], leak[col]*100, color=color, s=19, label=name)
    d.axhline(20, color=INK, linestyle="--", lw=1)
    d.set(xlabel="Label shuffle", ylabel="Balanced accuracy (%)", ylim=(0,100))
    d.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    for ax in axes.ravel():
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    fig.text(.045,.023,"A uses the final test set. B–D use development data only. The dashed line in D marks chance performance.", color=GREY, size=10)
    fig.savefig(OUT / "overview.svg", metadata={"Date": None})
    fig.savefig(OUT / "overview.png", dpi=100)
    plt.close(fig)


def explorer():
    data = pd.read_csv(OUT / "thresholds.csv")
    grouped = {label: group.sort_values("threshold").iloc[:, 2:].values.tolist()
               for label, group in data.groupby("withheld")}
    template = Path("explorer.html.in").read_text(encoding="utf-8")
    (OUT / "explorer.html").write_text(template.replace("__DATA__", json.dumps(grouped)), encoding="utf-8")


if __name__ == "__main__":
    overview()
    explorer()
