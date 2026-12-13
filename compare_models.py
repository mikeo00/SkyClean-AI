"""
SkyClean - compare classical ML models on the same features and the same splits.

For every model it measures
  * accuracy / macro-F1 on a clean held-out test set
  * how well it FINDS WRONG LABELS (20% of training labels flipped):
        AUC       : how well "unlikely given label" separates flipped from correct labels
        precision : share of the 5% most suspicious images that really were flipped
  * training time

Usage:   python compare_models.py            (uses skyclean_small.npz and features_cache.npz)
Output:  model_comparison.txt, model_comparison.png
"""
import sys
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

import main as sk

NPZ_PATH = sys.argv[1] if len(sys.argv) > 1 else sk.NPZ_PATH
N_SEEDS = 3
FLIP = 0.20
TOP = 0.05
NAMES = ["tree", "rf", "hgb", "svm", "svm_pca", "logreg", "mlp"]


def main():
    log = open("model_comparison.txt", "w", encoding="utf-8")
    sys.stdout = sk.Tee(sys.__stdout__, log)

    data = np.load(NPZ_PATH)
    X, y = data["X"], data["y"]
    F = sk.get_clean_features(X)
    groups = sk.find_duplicate_groups(X)
    cls = np.array(sorted(set(y)))
    col = {c: i for i, c in enumerate(cls)}

    res = {n: {"acc": [], "f1": [], "auc": [], "prec": [], "time": []} for n in NAMES}
    for s in range(N_SEEDS):
        tr, te = sk.grouped_split(y, groups, sk.SEED + s, sk.TEST_SIZE)
        Ftr, Fte, ytr, yte, gtr = F[tr], F[te], y[tr], y[te], groups[tr]
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)
        rng = np.random.default_rng(500 + s)
        y_noisy, flipped = sk.inject_noise(ytr, FLIP, rng)
        for name in NAMES:
            t0 = time.time()
            pred = sk.build_model(name).fit(Ftr, ytr).predict(Fte)
            res[name]["acc"].append(accuracy_score(yte, pred))
            res[name]["f1"].append(f1_score(yte, pred, average="macro"))
            proba = cross_val_predict(sk.build_model(name), Ftr, y_noisy, cv=cv, groups=gtr, method="predict_proba")
            self_conf = proba[np.arange(len(ytr)), [col[l] for l in y_noisy]]
            res[name]["auc"].append(roc_auc_score(flipped, -self_conf))
            flag = self_conf <= np.quantile(self_conf, TOP)
            res[name]["prec"].append((flag & flipped).sum() / max(flag.sum(), 1))
            res[name]["time"].append(time.time() - t0)
            print(f"seed {s + 1}/{N_SEEDS}  {sk.MODEL_LABELS[name]:<20} acc {res[name]['acc'][-1]:.3f}  "
                  f"AUC {res[name]['auc'][-1]:.3f}  ({res[name]['time'][-1]:.0f}s)")

    def ms(v, d=3):
        return f"{np.mean(v):.{d}f} +/- {np.std(v):.{d}f}"

    print("\n" + "=" * 100)
    print(f"MODEL COMPARISON  (mean +/- std over {N_SEEDS} seeds, same features, same splits)")
    print(f"label-error test: {int(FLIP * 100)}% of training labels flipped; precision = share of the "
          f"top {int(TOP * 100)}% flagged that were really flipped (chance = {FLIP:.2f})")
    print("=" * 100)
    print(f"{'model':<22}{'test accuracy':>18}{'macro-F1':>18}{'error-finding AUC':>20}{'precision':>16}{'time/seed':>11}")
    order = sorted(NAMES, key=lambda n: -np.mean(res[n]["acc"]))
    for n in order:
        r = res[n]
        print(f"{sk.MODEL_LABELS[n]:<22}{ms(r['acc']):>18}{ms(r['f1']):>18}{ms(r['auc']):>20}"
              f"{ms(r['prec'], 2):>16}{np.mean(r['time']):>10.0f}s")
    best_acc = order[0]
    best_auc = max(NAMES, key=lambda n: np.mean(res[n]["auc"]))
    print(f"\nbest test accuracy      : {sk.MODEL_LABELS[best_acc]}")
    print(f"best at finding errors  : {sk.MODEL_LABELS[best_auc]}")
    print(f"-> to use a different model everywhere, set MODEL = \"{best_auc}\" at the top of main.py")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        labels = [sk.MODEL_LABELS[n] for n in order]
        for ax, key, title, ylab in ((axes[0], "acc", "Classifying objects (clean labels)", "test accuracy"),
                                     (axes[1], "auc", "Finding wrong labels (20% flipped)", "AUC (0.5 = random)")):
            vals = [np.mean(res[n][key]) for n in order]
            errs = [np.std(res[n][key]) for n in order]
            ax.bar(range(len(order)), vals, yerr=errs, capsize=3, color="#2b6cb0")
            ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, rotation=30, ha="right")
            ax.set_ylabel(ylab); ax.set_title(title)
            ax.set_ylim(max(0, min(vals) - 0.1), min(1.0, max(vals) + 0.05))
        fig.suptitle(f"SkyClean model comparison (mean +/- std over {N_SEEDS} seeds)")
        plt.tight_layout(); plt.savefig("model_comparison.png", dpi=120); plt.close()
        print("saved model_comparison.png")
    except ImportError:
        print("matplotlib not installed, skipping chart")


if __name__ == "__main__":
    main()
