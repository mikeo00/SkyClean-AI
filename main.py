"""
SkyClean - classical ML for cleaner astronomical images and more reliable labels
(no deep learning: gradient boosting / random forest, hand-made features, classic filters)

GOAL 1 - image correction
  * degrade clean images (blur, noise, missing pixels/blocks) so the truth is known
  * DETECT the problem        : classifier on image-quality features
  * MEASURE its severity      : regressors (blur width, noise level)
  * FIX it                    : unsharp masking / non-local-means denoising / inpainting
  * score the fix with PSNR and SSIM against the original

GOAL 2 - label correction
  * flip a share of the training labels on purpose
  * rank images by how unlikely their given label is (5-fold cross-validated)
  * flag the most suspicious, then relabel OR remove them, retrain, test on clean data

LINK between the goals
  * do degraded images look "mislabelled" more often?  does restoring them help?

Everything is repeated over several random seeds and reported as mean +/- std.
Near-duplicate images (the dataset contains augmented copies) are grouped so that
copies of one picture never end up on both sides of a train/test split.

Usage:
    python main.py                      # uses skyclean_small.npz in this folder
    python main.py path/to/file.npz
Results are also written to results_summary.txt
"""
import os
import sys
import time
import warnings

# silence warnings in this process AND in the worker processes joblib starts
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings("ignore")

from collections import defaultdict

import numpy as np
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from skimage import restoration
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.filters import threshold_otsu
from skimage.measure import label as cc_label, regionprops, shannon_entropy
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ----------------------------------------------------------------------------
# Settings you can change
# ----------------------------------------------------------------------------
NPZ_PATH = "skyclean_small.npz"           # or: python main.py path/to/file.npz
FEATURE_CACHE = "features_cache.npz"      # object features of the clean images
N_SEEDS = 3                               # use 5 for the final report (slower)
MODEL = "rf"                             # classifier, see build_model(); run compare_models.py to choose
FLIP_RATES = [0.05, 0.10, 0.20, 0.30]     # share of training labels to corrupt
FLAG_FRACTIONS = [0.03, 0.05, 0.10, 0.20] # share of most suspicious images to flag
TEST_SIZE = 0.25
SEED = 42
SAVE_PICTURES = True                      # flagged_examples.png, restoration_examples.png

# Near-duplicate detection
DUP_CORR = 0.985                          # thumbnail correlation above this = same picture
DUP_MAD = 0.06                            # ...and mean pixel difference below this (0-1 scale)

# Restoration settings
UNSHARP_RADIUS = 3.0                      # blur is repaired with unsharp masking
UNSHARP_AMOUNT = 2.0
NLM_H = 0.6                               # higher = stronger denoising
MAX_HOLE_AREA = 800                       # zero-blobs bigger than this count as natural black sky

KINDS = ["clean", "blur", "noise", "mask", "saltpepper", "motion"]
CORRUPT = KINDS[1:]


# ============================================================================
# Object features (what is in the picture: star / planet / comet / ...)
# ============================================================================
def features(img):
    f = []
    hsv = rgb2hsv(img)
    for c in range(3):
        f += list(np.histogram(hsv[..., c], bins=8, range=(0, 1))[0] / hsv[..., c].size)
    px = img.reshape(-1, 3) / 255.0
    f += list(px.mean(0)) + list(px.std(0))
    s = hsv[..., 1]
    f += [s.mean(), s.std(), (s > 0.3).mean()]

    g = rgb2gray(img)
    h, w = g.shape
    yy, xx = np.indices(g.shape)
    r = np.hypot(yy - h / 2, xx - w / 2) / np.hypot(h / 2, w / 2)
    bins = np.minimum((r * 10).astype(int), 9)
    f += [g[bins == b].mean() for b in range(10)]

    g64 = ndi.zoom(g, 0.5)
    f += list(hog(g64, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1)))

    lbp = local_binary_pattern((g * 255).astype(np.uint8), 8, 1, "uniform")
    f += list(np.histogram(lbp, bins=10, range=(0, 10))[0] / lbp.size)

    f.append(ndi.laplace(g).var())
    f.append(np.hypot(ndi.sobel(g, 0), ndi.sobel(g, 1)).mean())
    f += [g.mean(), g.std(), (g > 0.5).mean(), (g > 0.2).mean(), (g < 0.1).mean()]
    f.append(shannon_entropy(g))

    t = threshold_otsu(g) if g.std() > 1e-3 else 0.5
    mask = g > t
    props = regionprops(cc_label(mask))
    f += [len(props), mask.mean()]
    if props:
        p = max(props, key=lambda q: q.area)
        cy, cx = p.centroid
        f += [
            p.area / g.size,
            p.eccentricity,
            p.solidity,
            p.axis_major_length / (p.axis_minor_length + 1e-6),
            np.hypot(cy - h / 2, cx - w / 2) / h,
        ]
    else:
        f += [0, 0, 0, 1, 0]

    border = np.concatenate([g[:8].ravel(), g[-8:].ravel(), g[:, :8].ravel(), g[:, -8:].ravel()])
    f += [border.mean(), g[h // 2 - 16:h // 2 + 16, w // 2 - 16:w // 2 + 16].mean()]
    return f


def object_features(images):
    return np.array(Parallel(n_jobs=-1)(delayed(features)(im) for im in images), dtype=np.float32)


def _fingerprint(X):
    import hashlib
    import inspect
    h = hashlib.md5(np.ascontiguousarray(X).tobytes())
    h.update(inspect.getsource(features).encode())   # editing features() also resets the cache
    return h.hexdigest()


def get_clean_features(X):
    """Object features of the clean images, cached on disk. The cache is tied to the exact
    images (a fingerprint), so a new dataset can never reuse features of an old one."""
    fp = _fingerprint(X)
    if os.path.exists(FEATURE_CACHE):
        cache = np.load(FEATURE_CACHE)
        if "fp" in cache.files and str(cache["fp"]) == fp:
            print(f"loaded cached features from {FEATURE_CACHE}")
            return cache["F"]
    print("extracting object features (about a minute)...")
    F = object_features(X)
    np.savez_compressed(FEATURE_CACHE, F=F, fp=np.array(fp))
    return F


MODEL_LABELS = {
    "tree": "Decision Tree",
    "rf": "Random Forest",
    "hgb": "Gradient Boosting",
    "svm": "SVM (RBF)",
    "svm_pca": "PCA + SVM",
    "logreg": "Logistic Regression",
    "mlp": "MLP (small)",
}


def build_model(name):
    """All classifiers return class probabilities, which the label auditor needs."""
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=0)
    if name == "rf":
        return RandomForestClassifier(n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=0)
    if name == "tree":
        return DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, class_weight="balanced", random_state=0)
    if name in ("svm", "svm_pca"):
        svm = CalibratedClassifierCV(SVC(C=5, gamma="scale", class_weight="balanced"),
                                     method="sigmoid", cv=3, ensemble=False)
        steps = [StandardScaler()]
        if name == "svm_pca":
            steps.append(PCA(n_components=0.95, random_state=0))
        return make_pipeline(*steps, svm)
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True, max_iter=400, random_state=0))
    raise ValueError(f"unknown model {name}")


def make_model():
    return build_model(MODEL)


# ============================================================================
# Near-duplicate detection and grouped splits
# ============================================================================
def find_duplicate_groups(X, corr_thr=None, mad_thr=None, verbose=True):
    """Group images that are the same picture (copies, flips, rotations, small edits).

    Each image becomes a 32x32 color thumbnail. Two images are duplicates when their
    thumbnails correlate above corr_thr (in any of the 8 flips/rotations) AND their
    mean pixel difference is below mad_thr. Returns an int group id per image.
    """
    corr_thr = DUP_CORR if corr_thr is None else corr_thr
    mad_thr = DUP_MAD if mad_thr is None else mad_thr
    n, size = len(X), X.shape[1]
    if size % 32 == 0:
        k = size // 32
        t = X.reshape(n, 32, k, 32, k, 3).mean(axis=(2, 4)).astype(np.float32) / 255.0
    else:
        from skimage.transform import resize
        t = np.stack([resize(im, (32, 32), anti_aliasing=True) for im in X]).astype(np.float32)

    def norm(v):
        v = v - v.mean(axis=1, keepdims=True)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def orient(a, o):
        a = a[:, ::-1] if o >= 4 else a
        return np.rot90(a, o % 4, axes=(1, 2))

    usable = t.reshape(n, -1).std(axis=1) > 0.02   # near-empty images cannot be matched reliably
    base = norm(t.reshape(n, -1))
    best = np.full((n, n), -1.0, np.float32)
    for o in range(8):
        best = np.maximum(best, base @ norm(orient(t, o).reshape(n, -1)).T)
    best = np.triu(best, 1)
    best[~usable, :] = -1
    best[:, ~usable] = -1
    cand = np.argwhere(best > corr_thr)

    parent = np.arange(n)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = 0
    for i, j in cand:
        if len(cand) <= 50000:
            mad = min(np.abs(t[i] - orient(t[j:j + 1], o)[0]).mean() for o in range(8))
            if mad > mad_thr:
                continue
        pairs += 1
        parent[find(i)] = find(j)
    groups = np.unique([find(i) for i in range(n)], return_inverse=True)[1]
    if verbose:
        sizes = np.bincount(groups)
        dup_imgs = int(sizes[sizes > 1].sum())
        print(f"near-duplicates: {pairs} duplicate pairs, {int((sizes > 1).sum())} groups, "
              f"{dup_imgs} of {n} images involved, largest group {sizes.max()}")
        if sizes.max() > 0.05 * n:
            print("  WARNING: very large group - raise DUP_CORR / lower DUP_MAD at the top of main.py")
    return groups


def grouped_split(y, groups, seed, test_size):
    """Stratified train/test split that keeps every duplicate group on one side."""
    n_splits = max(2, int(round(1 / test_size)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, te = next(sgkf.split(np.zeros(len(y)), y, groups))
    return tr, te


# ============================================================================
# GOAL 1: degradations, quality features, restoration
# ============================================================================
def degrade_blur(img, rng):
    sigma = rng.uniform(0.8, 4.0)
    out = ndi.gaussian_filter(img.astype(np.float32), sigma=(sigma, sigma, 0))
    return np.clip(out, 0, 255).astype(np.uint8), sigma


def degrade_noise(img, rng):
    sigma = rng.uniform(10, 35)  # on the 0-255 scale
    out = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8), sigma


def degrade_mask(img, rng):
    """Missing data: black blocks (lost tiles / bad columns) plus dead pixels."""
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(rng.integers(3, 7)):
        bh, bw = rng.integers(8, 25, 2)
        y0, x0 = rng.integers(0, h - bh), rng.integers(0, w - bw)
        out[y0:y0 + bh, x0:x0 + bw] = 0
    out[rng.random((h, w)) < rng.uniform(0.005, 0.02)] = 0
    return out, np.nan


def degrade_saltpepper(img, rng):
    """Random pixels (or single color channels) forced to pure black or pure white."""
    amount = rng.uniform(0.02, 0.10)
    shape = img.shape if rng.random() < 0.5 else img.shape[:2] + (1,)
    hit = np.broadcast_to(rng.random(shape) < amount, img.shape)
    value = np.broadcast_to(rng.integers(0, 2, shape) * 255, img.shape)
    return np.where(hit, value, img).astype(np.uint8), amount


def degrade_motion(img, rng):
    """Blur along a straight line, like camera shake or poor tracking."""
    length = int(rng.integers(7, 16))
    angle = rng.uniform(0, np.pi)
    kernel = np.zeros((length, length), np.float32)
    c = (length - 1) / 2
    for t in np.linspace(-c, c, 4 * length):
        kernel[int(round(c + t * np.sin(angle))), int(round(c + t * np.cos(angle)))] = 1
    kernel /= kernel.sum()
    out = ndi.convolve(img.astype(np.float32), kernel[..., None], mode="reflect")
    return np.clip(out, 0, 255).astype(np.uint8), length


DEGRADERS = {"blur": degrade_blur, "noise": degrade_noise, "mask": degrade_mask,
             "saltpepper": degrade_saltpepper, "motion": degrade_motion}


def _corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).mean() / (x.std() * y.std() + 1e-9))


_LAP = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
_BANDS = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5]


def quality_features(img):
    """Numbers that describe image QUALITY (sharpness, noise, holes), not content."""
    a = img.astype(np.float32) / 255.0
    g = a.mean(axis=2)
    h, w = g.shape
    f = []

    # sharpness
    lap = ndi.laplace(g)
    f += [lap.var(), np.abs(lap).mean()]
    gm = np.hypot(ndi.sobel(g, 1), ndi.sobel(g, 0))
    p50, p90, p99 = np.percentile(gm, [50, 90, 99])
    f += [gm.mean(), p90, p99, gm.max(), p99 / (p50 + 1e-4)]

    # noise level (Immerkaer estimate + robust residual estimates)
    conv = ndi.convolve(g, _LAP, mode="nearest")[1:-1, 1:-1]
    f.append(np.sqrt(np.pi / 2) / 6 * np.abs(conv).mean())
    res = g - ndi.median_filter(g, 3)
    f += [res.std(), np.median(np.abs(res)) * 1.4826]

    # sensor noise is independent per color channel, real structure is not
    r = [a[..., c] - ndi.median_filter(a[..., c], 3) for c in range(3)]
    f += [_corr(r[0], r[1]), _corr(r[1], r[2])]

    # how the image energy is spread over spatial frequencies
    power = np.fft.fftshift(np.abs(np.fft.fft2(g - g.mean())) ** 2)
    yy, xx = np.indices(power.shape)
    rr = np.hypot(yy - h / 2, xx - w / 2) / (h / 2)
    tot = power.sum() + 1e-9
    f += [power[(rr >= lo) & (rr < hi)].sum() / tot for lo, hi in zip(_BANDS[:-1], _BANDS[1:])]

    # missing data: exactly-black pixels and blobs
    z = img.max(axis=2) == 0
    f.append(z.mean())
    lab, n = ndi.label(z)
    if n:
        areas = np.bincount(lab.ravel())[1:]
        small = areas[areas <= MAX_HOLE_AREA]
        f += [n, (areas <= 2).sum(), ((areas >= 30) & (areas <= MAX_HOLE_AREA)).sum(),
              areas.max() / z.size, small.sum() / z.size]
    else:
        f += [0, 0, 0, 0, 0]

    f += [g.mean(), g.std(), np.percentile(g, 99)]

    # salt and pepper: pure black / white values that stick out from their neighbours
    diff = np.abs(a - ndi.median_filter(a, size=(3, 3, 1)))
    for v in (0, 255):
        f.append(((img == v) & (diff > 0.15)).mean())

    # motion blur: edges are much weaker along one direction than across it
    gx, gy = ndi.sobel(g, 1), ndi.sobel(g, 0)
    jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    f.append(np.hypot(jxx - jyy, 2 * jxy) / (jxx + jyy + 1e-9))
    return f


def quality_for_image(img, seed):
    """One clean image -> quality features + severity for its 4 versions."""
    rng = np.random.default_rng(seed)
    out = []
    for kind in KINDS:
        if kind == "clean":
            deg, sev = img, np.nan
        else:
            deg, sev = DEGRADERS[kind](img, rng)
        out.append((quality_features(deg), sev))
    return out


def build_detector_set(images, seed):
    res = Parallel(n_jobs=-1)(delayed(quality_for_image)(im, seed * 100003 + i) for i, im in enumerate(images))
    Q, kinds, sev = [], [], []
    for r in res:
        for k, (q, s) in zip(KINDS, r):
            Q.append(q); kinds.append(k); sev.append(s)
    return np.array(Q, np.float32), np.array(kinds), np.array(sev, np.float32)


def quality_matrix(images):
    return np.array(Parallel(n_jobs=-1)(delayed(quality_features)(im) for im in images), np.float32)


# ---- restoration -------------------------------------------------------------
def _u8(a):
    return np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)


def deblur(img, sigma=None):
    """Reflect-padded Wiener deconvolution using estimated blur sigma."""
    s = float(np.clip(2.0 if sigma is None else sigma, 0.5, 5.0))
    k = min(int(2 * np.ceil(3 * s) + 1), 31)
    ax = np.arange(k) - k // 2
    g = np.exp(-ax ** 2 / (2 * s ** 2))
    psf = np.outer(g, g)
    psf /= psf.sum()
    p = 20
    a = np.pad(img.astype(np.float32) / 255.0, ((p, p), (p, p), (0, 0)), mode="reflect")
    out = np.stack([restoration.wiener(a[..., c], psf, balance=0.03) for c in range(3)], -1)
    return _u8(np.clip(out[p:-p, p:-p], 0, 1))


def denoise(img, sigma):
    s = float(np.clip(sigma, 3, 60)) / 255.0
    a = img.astype(np.float32) / 255.0
    out = restoration.denoise_nl_means(
        a, patch_size=5, patch_distance=6, h=NLM_H * s, sigma=s, fast_mode=True, channel_axis=-1
    )
    return _u8(out)


def remove_saltpepper(img):
    """Replace only the pure black / white outliers with the local median."""
    med = ndi.median_filter(img, size=(3, 3, 1))
    bad = ((img == 0) | (img == 255)) & (np.abs(img.astype(np.int16) - med) > 40)
    return np.where(bad, med, img).astype(np.uint8)


def estimate_hole_mask(img):
    """Black blobs that are small enough to be lost data (not the natural black sky)."""
    z = img.max(axis=2) == 0
    lab, n = ndi.label(z)
    if n == 0:
        return z
    areas = np.bincount(lab.ravel())
    keep = areas <= MAX_HOLE_AREA
    keep[0] = False
    return keep[lab]


def inpaint(img):
    mask = estimate_hole_mask(img)
    if not mask.any():
        return img
    if max(img.shape[:2]) > 256:
        try:
            import cv2
            return cv2.inpaint(img, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        except ImportError:
            pass
    return _u8(restoration.inpaint_biharmonic(img, mask, channel_axis=-1))


def restore_and_score(orig, deg, kind_pred, sigma_blur, sigma_noise):
    if kind_pred == "blur":
        fixed = deblur(deg, sigma_blur)
    elif kind_pred == "noise":
        fixed = denoise(deg, sigma_noise)
    elif kind_pred == "mask":
        fixed = inpaint(deg)
    elif kind_pred == "saltpepper":
        fixed = remove_saltpepper(deg)
    else:
        fixed = deg
    def score(x):
        p = min(peak_signal_noise_ratio(orig, x, data_range=255), 60.0)
        s = structural_similarity(orig, x, channel_axis=-1, data_range=255)
        return p, s
    return fixed, score(deg), score(fixed)


# ============================================================================
# GOAL 1 experiment for one seed
# ============================================================================
def goal1_seed(X_tr, X_te, seed, R, keep_pictures):
    # --- train the detector and severity regressors on degraded TRAIN images
    Qtr, ktr, str_ = build_detector_set(X_tr, seed)
    det = HistGradientBoostingClassifier(random_state=0).fit(Qtr, ktr)
    reg_blur = HistGradientBoostingRegressor(random_state=0).fit(Qtr[ktr == "blur"], str_[ktr == "blur"])
    reg_noise = HistGradientBoostingRegressor(random_state=0).fit(Qtr[ktr == "noise"], str_[ktr == "noise"])

    # --- build degraded TEST images (kept, because we restore them below)
    rng = np.random.default_rng(seed * 7919 + 1)
    deg_imgs, deg_sev = {}, {}
    for kind in CORRUPT:
        out = [DEGRADERS[kind](im, rng) for im in X_te]
        deg_imgs[kind] = [o[0] for o in out]
        deg_sev[kind] = np.array([o[1] for o in out], np.float32)
    Q = {"clean": quality_matrix(X_te)}
    for kind in CORRUPT:
        Q[kind] = quality_matrix(deg_imgs[kind])

    # --- detection
    all_true, all_pred = [], []
    for kind in KINDS:
        pred = det.predict(Q[kind])
        R[("g1", "detect", kind)].append(float(np.mean(pred == kind)))
        all_true += [kind] * len(pred); all_pred += list(pred)
    R[("g1", "detect", "overall")].append(accuracy_score(all_true, all_pred))
    if seed == 0:
        R[("g1", "confusion")] = confusion_matrix(all_true, all_pred, labels=KINDS)

    # --- severity
    R[("g1", "mae_blur")].append(mean_absolute_error(deg_sev["blur"], reg_blur.predict(Q["blur"])))
    R[("g1", "mae_noise")].append(mean_absolute_error(deg_sev["noise"], reg_noise.predict(Q["noise"])))

    # --- restoration, driven by what the detector predicted (no cheating)
    restored = {}
    for kind in CORRUPT:
        kp = det.predict(Q[kind])
        sb = reg_blur.predict(Q[kind])
        sn = reg_noise.predict(Q[kind])
        res = Parallel(n_jobs=-1)(
            delayed(restore_and_score)(X_te[i], deg_imgs[kind][i], kp[i], sb[i], sn[i])
            for i in range(len(X_te))
        )
        restored[kind] = [r[0] for r in res]
        for name, j in (("before", 1), ("after", 2)):
            R[("g1", "psnr", kind, name)].append(float(np.mean([r[j][0] for r in res])))
            R[("g1", "ssim", kind, name)].append(float(np.mean([r[j][1] for r in res])))
    return deg_imgs, restored


# ============================================================================
# LINK: does degradation make labels look wrong?  does restoring help?
# ============================================================================
def link_seed(Ftr, ytr, Fte, yte, deg_imgs, restored, cv, R, proba_oof):
    cls = np.array(sorted(set(ytr)))
    col = {c: i for i, c in enumerate(cls)}
    # "suspicious" = the true label gets a lower probability than the 10% least-likely CLEAN train labels
    self_clean = proba_oof[np.arange(len(ytr)), [col[l] for l in ytr]]
    thr = np.quantile(self_clean, 0.10)
    model = make_model().fit(Ftr, ytr)
    yt_idx = np.array([col[l] for l in yte])

    def evaluate(name, F):
        p = model.predict_proba(F)
        R[("link", name, "acc")].append(float(np.mean(cls[p.argmax(1)] == yte)))
        ptrue = p[np.arange(len(yte)), yt_idx]
        R[("link", name, "ptrue")].append(float(ptrue.mean()))
        R[("link", name, "flag")].append(float(np.mean(ptrue < thr)))

    evaluate("clean", Fte)
    for kind in CORRUPT:
        evaluate(kind + " (degraded)", object_features(deg_imgs[kind]))
        evaluate(kind + " (restored)", object_features(restored[kind]))


# ============================================================================
# GOAL 2 experiment for one seed
# ============================================================================
def inject_noise(y_true, flip, rng):
    classes = np.array(sorted(set(y_true)))
    n = len(y_true)
    idx = rng.choice(n, int(flip * n), replace=False)
    y_noisy = y_true.copy()
    for i in idx:
        y_noisy[i] = rng.choice(classes[classes != y_true[i]])
    flipped = np.zeros(n, bool)
    flipped[idx] = True
    return y_noisy, flipped


def goal2_seed(Ftr, ytr, gtr, Fte, yte, cv, seed, R, clean_test_acc, keep):
    n = len(ytr)
    cls = np.array(sorted(set(ytr)))
    col = {c: i for i, c in enumerate(cls)}
    for flip in FLIP_RATES:
        rng = np.random.default_rng(1000 * seed + int(flip * 100))
        y_noisy, flipped = inject_noise(ytr, flip, rng)
        proba = cross_val_predict(make_model(), Ftr, y_noisy, cv=cv, groups=gtr, method="predict_proba")
        pred = cls[proba.argmax(1)]
        self_conf = proba[np.arange(n), [col[l] for l in y_noisy]]

        R[("g2", flip, "before")].append(float(np.mean(y_noisy == ytr)))
        for q in FLAG_FRACTIONS:
            flag = self_conf <= np.quantile(self_conf, q)
            tp = (flag & flipped).sum()
            fixed = np.where(flag & (pred != y_noisy), pred, y_noisy)
            R[("g2", flip, "precision", q)].append(tp / max(flag.sum(), 1))
            R[("g2", flip, "recall", q)].append(tp / flipped.sum())
            R[("g2", flip, "after", q)].append(float(np.mean(fixed == ytr)))

        # retrain: flag as many images as the noise rate (it can be estimated in practice)
        flag = self_conf <= np.quantile(self_conf, flip)
        y_fixed = np.where(flag & (pred != y_noisy), pred, y_noisy)
        R[("g2", flip, "acc_clean")].append(clean_test_acc)
        R[("g2", flip, "acc_noisy")].append(accuracy_score(yte, make_model().fit(Ftr, y_noisy).predict(Fte)))
        R[("g2", flip, "acc_relabel")].append(accuracy_score(yte, make_model().fit(Ftr, y_fixed).predict(Fte)))
        kp = ~flag
        R[("g2", flip, "acc_remove")].append(accuracy_score(yte, make_model().fit(Ftr[kp], y_noisy[kp]).predict(Fte)))

        if keep is not None and flip == min(FLIP_RATES, key=lambda f: abs(f - 0.20)):
            keep["g2"] = (y_noisy, pred, self_conf)


# ============================================================================
# Reporting
# ============================================================================
def ms(values, digits=3):
    v = np.array(values, float)
    return f"{v.mean():.{digits}f} +/- {v.std():.{digits}f}"


def report(R, n_seeds):
    print("\n" + "#" * 78)
    print(f"RESULTS  (mean +/- std over {n_seeds} random seeds)")
    print("#" * 78)

    print("\n--- Object classifier on CLEAN labels ---")
    print("cross-validated accuracy:", ms(R[("clean", "cv_acc")]))
    print("clean test accuracy     :", ms(R[("clean", "test_acc")]))

    print("\n" + "=" * 78)
    print("GOAL 1: IMAGE CORRECTION")
    print("=" * 78)
    print("\nDetecting what is wrong with an image (accuracy per true condition):")
    for kind in KINDS + ["overall"]:
        print(f"  {kind:>8}: {ms(R[('g1', 'detect', kind)])}")
    print("\nConfusion matrix, seed 0 (rows = truth, cols = prediction):", KINDS)
    print(R[("g1", "confusion")])
    print("\nSeverity regressors (mean absolute error):")
    print(f"  blur width  (true range 0.8-4.0 px) : {ms(R[('g1', 'mae_blur')])}")
    print(f"  noise level (true range 10-35)      : {ms(R[('g1', 'mae_noise')])}")
    print("\nRestoration quality vs the original (higher is better):")
    print(f"  {'problem':>8} | {'PSNR before':>17} -> {'PSNR after':>17} | {'SSIM before':>17} -> {'SSIM after':>17}")
    for kind in CORRUPT:
        print(f"  {kind:>8} | {ms(R[('g1', 'psnr', kind, 'before')], 2):>17} -> {ms(R[('g1', 'psnr', kind, 'after')], 2):>17} | "
              f"{ms(R[('g1', 'ssim', kind, 'before')]):>17} -> {ms(R[('g1', 'ssim', kind, 'after')]):>17}")

    print("\n" + "=" * 78)
    print("LINK: do bad images make GOOD labels look wrong?")
    print("=" * 78)
    print("flag rate = share of correctly-labelled test images that the label auditor would call suspicious")
    print("(by construction about 0.10 on clean images)\n")
    print(f"  {'condition':<20} {'accuracy':>16} {'P(true label)':>16} {'false flag rate':>18}")
    names = ["clean"] + [f"{k} ({s})" for k in CORRUPT for s in ("degraded", "restored")]
    for name in names:
        print(f"  {name:<20} {ms(R[('link', name, 'acc')]):>16} {ms(R[('link', name, 'ptrue')]):>16} {ms(R[('link', name, 'flag')]):>18}")

    print("\n" + "=" * 78)
    print("GOAL 2: LABEL CORRECTION")
    print("=" * 78)
    for flip in FLIP_RATES:
        print(f"\n--- {int(flip * 100)}% of training labels flipped (labels correct before: {ms(R[('g2', flip, 'before')])}) ---")
        print(f"  {'flag top':>8} | {'precision':>15} | {'recall':>15} | {'labels correct after':>21}")
        for q in FLAG_FRACTIONS:
            print(f"  {q:>8.0%} | {ms(R[('g2', flip, 'precision', q)], 2):>15} | {ms(R[('g2', flip, 'recall', q)], 2):>15} | "
                  f"{ms(R[('g2', flip, 'after', q)]):>21}")
        print("  test accuracy (clean test set):")
        for key, label in (("acc_clean", "trained on clean labels"), ("acc_noisy", "trained on noisy labels"),
                           ("acc_relabel", "flagged images relabelled"), ("acc_remove", "flagged images removed")):
            print(f"    {label:<28}: {ms(R[('g2', flip, key)])}")


class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s)
    def flush(self):
        for f in self.files:
            f.flush()


# ============================================================================
# Pictures
# ============================================================================
def save_flagged_picture(X_img, y_noisy, y_true, pred, self_conf, path="flagged_examples.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort(self_conf)[:20]
    fig, axes = plt.subplots(4, 5, figsize=(13, 11))
    for ax, i in zip(axes.ravel(), order):
        ax.imshow(X_img[i])
        ax.set_title(f"given: {y_noisy[i]}\nSkyClean: {pred[i]}", fontsize=9,
                     color="green" if y_noisy[i] != y_true[i] else "red")
        ax.axis("off")
    fig.suptitle("20 most suspicious labels (green = really mislabelled, red = false alarm)")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()
    print(f"saved {path}")


def save_restoration_picture(X_te, deg_imgs, restored, path="restoration_examples.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(CORRUPT), 6, figsize=(16, 2.8 * len(CORRUPT)))
    for r, kind in enumerate(CORRUPT):
        for j, i in enumerate((0, 1)):
            for c, (img, title) in enumerate(((X_te[i], "original"), (deg_imgs[kind][i], f"{kind}"), (restored[kind][i], "restored"))):
                ax = axes[r, j * 3 + c]
                ax.imshow(img); ax.set_title(title, fontsize=10); ax.axis("off")
    fig.suptitle("SkyClean image correction: original | damaged | restored")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()
    print(f"saved {path}")


# ============================================================================
# Main
# ============================================================================
def save_charts(R, n_seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def mean(key):
        return float(np.mean(R[key]))

    def std(key):
        return float(np.std(R[key]))

    # ---- chart 1: confusion matrix of the object classifier (clean labels)
    cm = np.array(R[("clean", "confusion")], float)
    classes = R[("clean", "classes")]
    pct = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=30)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{pct[i, j]:.0%}\n({int(cm[i, j])})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xlabel("predicted"); ax.set_ylabel("true label")
    ax.set_title(f"Object classifier: {MODEL_LABELS[MODEL]} (clean labels, seed 0)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=120); plt.close()

    # ---- chart 2: label correction results
    flips = FLIP_RATES
    x = np.arange(len(flips))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    q = FLAG_FRACTIONS[0]
    prec = [mean(("g2", f, "precision", q)) for f in flips]
    err = [std(("g2", f, "precision", q)) for f in flips]
    ax.bar(x - 0.2, prec, 0.4, yerr=err, capsize=3, label=f"SkyClean (top {q:.0%} flagged)", color="#2b6cb0")
    ax.bar(x + 0.2, flips, 0.4, label="random guessing", color="#bbbbbb")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(f * 100)}%" for f in flips])
    ax.set_xlabel("share of training labels flipped"); ax.set_ylabel("precision (share of flags that are real errors)")
    ax.set_ylim(0, 1); ax.set_title("Finding wrong labels"); ax.legend()
    ax = axes[1]
    series = [("acc_clean", "trained on clean labels", "#555555"), ("acc_noisy", "trained on noisy labels", "#d9534f"),
              ("acc_relabel", "flagged relabelled", "#f0ad4e"), ("acc_remove", "flagged removed", "#2b9348")]
    for k, (key, label, color) in enumerate(series):
        vals = [mean(("g2", f, key)) for f in flips]
        errs = [std(("g2", f, key)) for f in flips]
        ax.bar(x + (k - 1.5) * 0.2, vals, 0.2, yerr=errs, capsize=2, label=label, color=color)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(f * 100)}%" for f in flips])
    ax.set_xlabel("share of training labels flipped"); ax.set_ylabel("test accuracy (clean test set)")
    lo = min(mean(("g2", f, "acc_noisy")) for f in flips)
    hi = max(mean(("g2", f, "acc_clean")) for f in flips)
    ax.set_ylim(max(0, lo - 0.1), min(1.0, hi + 0.1)); ax.set_title("Effect on the final classifier"); ax.legend(fontsize=8)
    fig.suptitle(f"SkyClean label correction (mean +/- std over {n_seeds} seeds)")
    plt.tight_layout(); plt.savefig("goal2_results.png", dpi=120); plt.close()

    # ---- chart 3: image correction results
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    x = np.arange(len(KINDS))
    vals = [mean(("g1", "detect", k)) for k in KINDS]
    errs = [std(("g1", "detect", k)) for k in KINDS]
    ax.bar(x, vals, yerr=errs, capsize=3, color="#2b6cb0")
    ax.set_xticks(x); ax.set_xticklabels(KINDS); ax.set_ylim(0.5, 1.005)
    ax.set_ylabel("detection accuracy"); ax.set_title("Detecting image damage")
    ax = axes[1]
    x = np.arange(len(CORRUPT))
    before = [mean(("g1", "psnr", k, "before")) for k in CORRUPT]
    after = [mean(("g1", "psnr", k, "after")) for k in CORRUPT]
    ax.bar(x - 0.2, before, 0.4, label="damaged", color="#d9534f")
    ax.bar(x + 0.2, after, 0.4, label="restored", color="#2b9348")
    for i in range(len(CORRUPT)):
        ax.text(x[i] + 0.2, after[i] + 0.3, f"+{after[i] - before[i]:.1f} dB", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(CORRUPT); ax.set_ylabel("PSNR vs original (dB, higher is better)")
    ax.set_title("Restoration quality"); ax.legend()
    fig.suptitle(f"SkyClean image correction (mean over {n_seeds} seeds)")
    plt.tight_layout(); plt.savefig("goal1_results.png", dpi=120); plt.close()
    print("saved confusion_matrix.png, goal2_results.png, goal1_results.png")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else NPZ_PATH
    log = open("results_summary.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)

    data = np.load(path)
    X, y = data["X"], data["y"]
    print("images:", X.shape, "| classes:", {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))})
    print("classifier:", MODEL_LABELS[MODEL])
    F = get_clean_features(X)
    print("object feature matrix:", F.shape)
    groups = find_duplicate_groups(X)

    R = defaultdict(list)
    keep = {}
    t0 = time.time()
    for s in range(N_SEEDS):
        print(f"\n######## seed {s + 1}/{N_SEEDS}  (elapsed {time.time() - t0:.0f}s) ########")
        tr, te = grouped_split(y, groups, SEED + s, TEST_SIZE)
        Ftr, Fte, ytr, yte, gtr = F[tr], F[te], y[tr], y[te], groups[tr]
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)

        # classifier quality on clean labels (caps everything else)
        proba_oof = cross_val_predict(make_model(), Ftr, ytr, cv=cv, groups=gtr, method="predict_proba")
        cls = np.array(sorted(set(ytr)))
        p = cls[proba_oof.argmax(1)]
        R[("clean", "cv_acc")].append(float(np.mean(p == ytr)))
        clean_test_acc = accuracy_score(yte, make_model().fit(Ftr, ytr).predict(Fte))
        R[("clean", "test_acc")].append(clean_test_acc)
        if s == 0:
            R[("clean", "confusion")] = confusion_matrix(ytr, p, labels=cls)
            R[("clean", "classes")] = list(cls)
            print("\nclean-label classification report (seed 0):")
            print(classification_report(ytr, p))
            print("confusion matrix (rows = true, cols = predicted):", list(cls))
            print(confusion_matrix(ytr, p, labels=cls))

        print("goal 1: degrade, detect, restore...")
        deg_imgs, restored = goal1_seed(X[tr], X[te], s, R, keep_pictures=(s == 0))
        if s == 0:
            keep["g1"] = (X[te], deg_imgs, restored)
        print("link: object classifier on damaged / restored images...")
        link_seed(Ftr, ytr, Fte, yte, deg_imgs, restored, cv, R, proba_oof)
        print("goal 2: label noise experiments...")
        goal2_seed(Ftr, ytr, gtr, Fte, yte, cv, s, R, clean_test_acc, keep if s == 0 else None)
        if s == 0:
            keep["tr"] = (X[tr], ytr)

    report(R, N_SEEDS)

    if SAVE_PICTURES:
        try:
            Xte0, deg0, res0 = keep["g1"]
            save_restoration_picture(Xte0, deg0, res0)
            y_noisy, pred, self_conf = keep["g2"]
            Xtr0, ytr0 = keep["tr"]
            save_flagged_picture(Xtr0, y_noisy, ytr0, pred, self_conf)
            save_charts(R, N_SEEDS)
        except ImportError:
            print("matplotlib not installed, skipping pictures (py -3.13 -m pip install matplotlib)")
    print(f"\ntotal time: {(time.time() - t0) / 60:.1f} min   (summary saved to results_summary.txt)")


if __name__ == "__main__":
    main()
