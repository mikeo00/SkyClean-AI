"""
SkyClean - train the FINAL models on all images and save them for predict.py

Saves models/skyclean.joblib containing
  * object classifier            (comet / galaxy / nebula / planet / star)
  * damage detector              (clean / blur / noise / missing data)
  * blur-width and noise-level regressors
  * the cut-off the label auditor uses to call a label suspicious

Usage:
    python train_final.py                      # skyclean_small.npz, classifier from main.py
    python train_final.py my_data.npz --model rf
"""
import argparse
import os
import time
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

import main as sk

AUDIT_QUANTILE = 0.10   # a label is "suspicious" if the model finds it less likely than
                        # the least likely 10% of correct training labels
TAU_FLOOR = 0.05        # a label the model rates below 5% is always suspicious, however overconfident the model is
FIX_CONFIDENCE = 0.50   # only suggest a replacement label when the model is at least this sure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?", default=sk.NPZ_PATH)
    ap.add_argument("--model", default=sk.MODEL, choices=sorted(sk.MODEL_LABELS))
    ap.add_argument("--out", default=os.path.join("models", "skyclean.joblib"))
    args = ap.parse_args()

    t0 = time.time()
    data = np.load(args.npz)
    X, y = data["X"], data["y"]
    print(f"{len(y)} images, classes: {sorted(set(y))}")
    F = sk.get_clean_features(X)
    groups = sk.find_duplicate_groups(X)

    # --- object classifier + audit cut-off (from out-of-fold predictions, so it is honest)
    print(f"training object classifier: {sk.MODEL_LABELS[args.model]}")
    cls = np.array(sorted(set(y)))
    col = {c: i for i, c in enumerate(cls)}
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    # also try learning from blurred copies, and keep that only if it really helps
    print("testing whether blurred training copies help (takes a few minutes)...")
    rng = np.random.default_rng(1)
    FB = sk.object_features([sk.degrade_blur(im, rng)[0] for im in X])
    plain, aug, plain_blur, aug_blur = (np.zeros((len(y), len(cls))) for _ in range(4))
    for tr, te in cv.split(F, y, groups):   # an image and its blurred copy stay in the same fold
        m = sk.build_model(args.model).fit(F[tr], y[tr])
        plain[te], plain_blur[te] = m.predict_proba(F[te]), m.predict_proba(FB[te])
        m = sk.build_model(args.model).fit(np.vstack([F[tr], FB[tr]]), np.concatenate([y[tr], y[tr]]))
        aug[te], aug_blur[te] = m.predict_proba(F[te]), m.predict_proba(FB[te])

    def acc(p):
        return float(np.mean(cls[p.argmax(1)] == y))

    print(f"  without blurred copies: clean {acc(plain):.3f}, blurred {acc(plain_blur):.3f}")
    print(f"  with blurred copies   : clean {acc(aug):.3f}, blurred {acc(aug_blur):.3f}")
    use_blur = acc(aug_blur) > acc(plain_blur) and acc(aug) >= acc(plain) - 0.01
    print("  -> using blurred copies" if use_blur else "  -> not using them")
    proba = aug if use_blur else plain
    self_conf = proba[np.arange(len(y)), [col[l] for l in y]]
    tau_raw = float(np.quantile(self_conf, AUDIT_QUANTILE))
    tau = max(tau_raw, TAU_FLOOR)
    print(f"cross-validated accuracy: {np.mean(cls[proba.argmax(1)] == y):.3f}")
    print(f"label auditor cut-off: P(given label) < {tau:.3f}  (10% quantile was {tau_raw:.3f}, floor {TAU_FLOOR})")
    if use_blur:
        clf = sk.build_model(args.model).fit(np.vstack([F, FB]), np.concatenate([y, y]))
    else:
        clf = sk.build_model(args.model).fit(F, y)

    # --- damage detector and severity regressors
    print("training damage detector (degrading every image several ways, takes a few minutes)...")
    Q, kinds, sev = sk.build_detector_set(X, seed=0)
    detector = HistGradientBoostingClassifier(random_state=0).fit(Q, kinds)
    reg_blur = HistGradientBoostingRegressor(random_state=0).fit(Q[kinds == "blur"], sev[kinds == "blur"])
    reg_noise = HistGradientBoostingRegressor(random_state=0).fit(Q[kinds == "noise"], sev[kinds == "noise"])

    bundle = {
        "clf": clf, "classes": [str(c) for c in cls], "model_name": args.model,
        "detector": detector, "reg_blur": reg_blur, "reg_noise": reg_noise,
        "tau": tau, "fix_confidence": FIX_CONFIDENCE, "image_size": int(X.shape[1]),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    joblib.dump(bundle, args.out, compress=3)
    print(f"saved {args.out}  ({os.path.getsize(args.out) / 1e6:.1f} MB, {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()