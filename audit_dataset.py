"""
SkyClean - audit a labelled dataset for REAL wrong labels (nothing is injected here)

Every image is scored by a model that never saw it (5-fold cross-validation, duplicates
kept together). An image is flagged when the model thinks its given label is unlikely
AND prefers a different class.

Usage:
    python audit_dataset.py                      # skyclean_small.npz
    python audit_dataset.py my.npz --top 30      # 30 most suspicious images per class
    python audit_dataset.py --remove-flagged     # also write skyclean_cleaned.npz

Writes: dataset_audit.txt, dataset_audit.csv, audit_<class>.png (look at these!)
"""
import argparse
import csv
import sys
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

import main as sk


def contact_sheet(X, idx, given, pred, conf, path, title, cols=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.9 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), idx):
        ax.imshow(X[i])
        ax.set_title(f"#{i}  model: {pred[i]} {conf[i]:.0%}", fontsize=8)
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?", default=sk.NPZ_PATH)
    ap.add_argument("--top", type=int, default=20, help="images per contact sheet")
    ap.add_argument("--flag-fraction", type=float, default=0.10,
                    help="flag at most this share of all images (the least likely labels)")
    ap.add_argument("--remove-flagged", action="store_true", help="also write skyclean_cleaned.npz")
    args = ap.parse_args()

    log = open("dataset_audit.txt", "w", encoding="utf-8")
    sys.stdout = sk.Tee(sys.__stdout__, log)

    data = np.load(args.npz)
    X, y = data["X"], data["y"]
    n = len(y)
    F = sk.get_clean_features(X)
    groups = sk.find_duplicate_groups(X)
    cls = np.array(sorted(set(y)))
    col = {c: i for i, c in enumerate(cls)}

    print(f"auditing {n} images with {sk.MODEL_LABELS[sk.MODEL]} (5-fold, nothing injected)...")
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    proba = cross_val_predict(sk.make_model(), F, y, cv=cv, groups=groups, method="predict_proba")
    pred = cls[proba.argmax(1)]
    conf = proba.max(1)
    p_given = proba[np.arange(n), [col[l] for l in y]]
    tau = np.quantile(p_given, args.flag_fraction)
    flagged = (pred != y) & (p_given <= tau)

    print(f"model agrees with the given label on {np.mean(pred == y):.1%} of images")
    print(f"flagged {flagged.sum()} images ({flagged.mean():.1%}): the given label gets under "
          f"{tau:.0%} probability and the model prefers another class\n")

    print(f"{'class':<10}{'images':>8}{'model agrees':>14}{'flagged':>9}{'share':>8}   most common suggestion")
    for c in cls:
        m = y == c
        fl = flagged & m
        sug = ""
        if fl.any():
            vals, cnt = np.unique(pred[fl], return_counts=True)
            order = np.argsort(-cnt)
            sug = ", ".join(f"{vals[i]} ({cnt[i]})" for i in order[:3])
        print(f"{c:<10}{m.sum():>8}{np.mean(pred[m] == c):>14.0%}{fl.sum():>9}{fl.sum() / m.sum():>8.0%}   {sug}")

    print("\nflagged images: given label (rows) -> what the model thinks (columns)")
    print(" " * 10 + "".join(f"{c:>9}" for c in cls))
    for c in cls:
        print(f"{c:<10}" + "".join(f"{int((flagged & (y == c) & (pred == d)).sum()):>9}" for d in cls))

    with open("dataset_audit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "given_label", "model_label", "model_confidence", "p_given_label", "flagged"])
        for i in np.argsort(p_given):
            w.writerow([i, y[i], pred[i], f"{conf[i]:.3f}", f"{p_given[i]:.3f}", int(flagged[i])])
    print("\nsaved dataset_audit.csv (sorted most suspicious first; index = position in the npz file)")

    try:
        for c in cls:
            idx = np.where((y == c) & (pred != y))[0]
            idx = idx[np.argsort(p_given[idx])][:args.top]
            if len(idx):
                contact_sheet(X, idx, y, pred, conf, f"audit_{c}.png",
                              f"given label '{c}': the {len(idx)} images the model most doubts")
        print("saved audit_<class>.png - open them and count how many really are wrong")
    except ImportError:
        print("matplotlib not installed, skipping pictures")

    if args.remove_flagged:
        np.savez_compressed("skyclean_cleaned.npz", X=X[~flagged], y=y[~flagged])
        print(f"saved skyclean_cleaned.npz ({(~flagged).sum()} images, {flagged.sum()} removed)")


if __name__ == "__main__":
    main()
