"""
SkyClean - use the trained system on new images

For each image SkyClean
  1. checks the image quality (blur / noise / missing data) and repairs it
  2. predicts the object: comet, galaxy, nebula, planet or star
  3. if you tell it the label that came with the image, it checks whether that label
     looks wrong and suggests a better one

Examples:
    python predict.py picture.jpg
    python predict.py picture.jpg --label star
    python predict.py my_images --folder-labels      # folder name = the given label
Run train_final.py first (it creates models/skyclean.joblib).
"""
import argparse
import csv
import os
import sys
import numpy as np
import joblib
from PIL import Image

import main as sk

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_SIDE = 1024


def load_image(path, size=None, max_side=MAX_SIDE):
    """Load RGB image, capping very large photos at max_side unless exact size is requested."""
    im = Image.open(path).convert("RGB")
    if size is not None:
        return np.asarray(im.resize((size, size)))
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(im)


def _quality_patches(img, size):
    """Sample native 1:1 crops so resizing does not hide blur or noise."""
    h, w = img.shape[:2]
    if h < size or w < size or (h == size and w == size):
        return [np.asarray(Image.fromarray(img).resize((size, size)))]
    cy, cx = (h - size) // 2, (w - size) // 2
    y1, x1 = min(h - size, h // 4), min(w - size, w // 4)
    y2, x2 = max(0, 3 * h // 4 - size), max(0, 3 * w // 4 - size)
    candidates = [img[y1:y1 + size, x1:x1 + size], img[y1:y1 + size, x2:x2 + size],
                  img[y2:y2 + size, x1:x1 + size], img[y2:y2 + size, x2:x2 + size]]
    active = [p for p in candidates if p.std() > 5.0]
    active.sort(key=lambda p: p.std(), reverse=True)
    return [img[cy:cy + size, cx:cx + size]] + active[:2]


def audit(given, classes, proba, tau, fix_conf):
    """Decide whether the label that came with the image looks wrong."""
    if given is None:
        return None, None
    if given not in classes:
        return f"UNKNOWN LABEL '{given}' (SkyClean knows: {', '.join(classes)})", None
    top = int(np.argmax(proba))
    p_given = float(proba[classes.index(given)])
    if classes[top] == given:
        return "label looks CORRECT", None
    if p_given < tau and proba[top] >= fix_conf:
        return "label is probably WRONG", classes[top]
    if p_given < tau:
        return "label is SUSPICIOUS (not sure what it is instead, please review)", None
    return "label is plausible (the model slightly prefers another class)", None


def analyse(img, B, given=None):
    size = B["image_size"]
    q = np.array([sk.quality_features(p) for p in _quality_patches(img, size)], np.float32)
    det = B["detector"]
    dprob = det.predict_proba(q).mean(axis=0)
    damage = str(det.classes_[int(dprob.argmax())])
    severity, repaired = None, img
    if damage == "blur":
        severity = float(B["reg_blur"].predict(q).mean())
        repaired = sk.deblur(img, severity)
    elif damage == "noise":
        severity = float(B["reg_noise"].predict(q).mean())
        repaired = sk.denoise(img, severity)
    elif damage == "mask":
        repaired = sk.inpaint(img)
    elif damage == "saltpepper":
        repaired = sk.remove_saltpepper(img)

    # sharpening did not help classification in our tests, so blurry images are classified as they are
    seen = repaired if damage in ("noise", "mask", "saltpepper") else img
    if seen.shape[:2] != (size, size):
        seen = np.asarray(Image.fromarray(seen).resize((size, size)))
    proba = B["clf"].predict_proba(np.array(sk.features(seen), np.float32)[None])[0]
    classes = list(B["classes"])
    order = np.argsort(-proba)
    verdict, suggestion = audit(given, classes, proba, B["tau"], B["fix_confidence"])
    return {
        "damage": damage, "damage_conf": float(dprob.max()), "severity": severity, "repaired": repaired,
        "predicted": classes[order[0]], "confidence": float(proba[order[0]]),
        "top3": [(classes[i], float(proba[i])) for i in order[:3]],
        "given": given, "p_given": float(proba[classes.index(given)]) if given in classes else None,
        "verdict": verdict, "suggested": suggestion,
    }


def describe(r):
    lines = []
    dmg = {"clean": "no damage found", "blur": "BLURRY", "noise": "NOISY", "mask": "MISSING PIXELS / BLOCKS",
           "saltpepper": "SALT AND PEPPER NOISE", "motion": "MOTION BLUR"}[r["damage"]]
    extra = ""
    if r["damage"] == "blur":
        extra = f" (blur width about {r['severity']:.1f}px) -> sharpened"
    elif r["damage"] == "noise":
        extra = f" (noise level about {r['severity']:.0f}/255) -> denoised"
    elif r["damage"] == "mask":
        extra = " -> filled in"
    elif r["damage"] == "saltpepper":
        extra = " -> bad pixels replaced"
    elif r["damage"] == "motion":
        extra = " -> detected only, not repaired"
    lines.append(f"image quality : {dmg}{extra}  [{r['damage_conf']:.0%} sure]")
    lines.append("object        : " + ", ".join(f"{c} {p:.0%}" for c, p in r["top3"]))
    if r["given"] is not None:
        pg = "n/a" if r["p_given"] is None else f"{r['p_given']:.0%}"
        lines.append(f"given label   : {r['given']}  (SkyClean's probability for it: {pg})")
        lines.append(f"verdict       : {r['verdict']}")
        if r["suggested"]:
            lines.append(f"suggested fix : {r['suggested']}  [{r['confidence']:.0%} sure]")
    return lines


def save_picture(img, r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6))
    axes[0].imshow(img); axes[0].set_title("input"); axes[0].axis("off")
    axes[1].imshow(r["repaired"]); axes[1].set_title("after SkyClean repair" if r["damage"] != "clean" else "no repair needed")
    axes[1].axis("off")
    fig.text(0.06, 0.03, "\n".join(describe(r)), ha="left", va="bottom", fontsize=9, family="monospace")
    plt.tight_layout(rect=(0, 0.22, 1, 0.97))
    plt.savefig(path, dpi=110); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="an image file or a folder of images")
    ap.add_argument("--label", help="the label that came with the image (single image only)")
    ap.add_argument("--folder-labels", action="store_true", help="use each image's parent folder name as its given label")
    ap.add_argument("--model", default=os.path.join("models", "skyclean.joblib"))
    ap.add_argument("--out", default="skyclean_output", help="where to write pictures / the csv")
    ap.add_argument("--no-pictures", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        sys.exit(f"{args.model} not found - run train_final.py first")
    B = joblib.load(args.model)
    size = B["image_size"]

    if os.path.isdir(args.path):
        files = sorted(os.path.join(d, f) for d, _, fs in os.walk(args.path) for f in fs
                       if os.path.splitext(f)[1].lower() in IMG_EXT)
    else:
        files = [args.path]
    if not files:
        sys.exit("no images found")
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for k, f in enumerate(files):
        given = args.label
        if args.folder_labels:
            given = os.path.basename(os.path.dirname(f)).lower()
        img = load_image(f)
        r = analyse(img, B, given)
        if len(files) == 1:
            print(f"\n{f}")
            print("\n".join("  " + l for l in describe(r)))
        else:
            flag = "" if not r["suggested"] else f"  <-- label '{r['given']}' looks wrong, suggest '{r['suggested']}'"
            print(f"[{k + 1}/{len(files)}] {os.path.relpath(f, args.path)}: {r['predicted']} ({r['confidence']:.0%}), "
                  f"{r['damage']}{flag}")
        rows.append([f, r["damage"], f"{r['damage_conf']:.3f}", "" if r["severity"] is None else f"{r['severity']:.2f}",
                     r["predicted"], f"{r['confidence']:.3f}", r["given"] or "",
                     "" if r["p_given"] is None else f"{r['p_given']:.3f}", r["verdict"] or "", r["suggested"] or ""])
        if not args.no_pictures and (len(files) == 1 or r["suggested"] or r["damage"] != "clean"):
            try:
                stem = os.path.splitext(os.path.basename(f))[0]
                save_picture(img, r, os.path.join(args.out, f"{stem}_skyclean.png"))
            except ImportError:
                args.no_pictures = True

    csv_path = os.path.join(args.out, "skyclean_predictions.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "damage", "damage_confidence", "severity", "predicted", "confidence",
                    "given_label", "p_given_label", "verdict", "suggested_label"])
        w.writerows(rows)
    print(f"\nsaved {csv_path}" + ("" if args.no_pictures else f" and pictures in {args.out}/"))
    if args.folder_labels or args.label:
        fixes = sum(1 for r in rows if r[9])
        print(f"{fixes} of {len(rows)} labels flagged as probably wrong")


if __name__ == "__main__":
    main()
