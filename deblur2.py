import numpy as np
import main as sk
from scipy import ndimage as ndi
from skimage import restoration

X = np.load("skyclean_small.npz")["X"][::20]          # 100 images
rng = np.random.default_rng(0)
blurred = [sk.degrade_blur(im, rng) for im in X]

def psnr(a, b):
    return sk.peak_signal_noise_ratio(a, b, data_range=255)

def psf(sigma):
    k = min(int(2 * np.ceil(3 * sigma) + 1), 31)
    ax = np.arange(k) - k // 2
    g = np.exp(-ax ** 2 / (2 * sigma ** 2))
    p = np.outer(g, g)
    return p / p.sum()

def rl(img, sigma, iters):
    a = img.astype(np.float32) / 255
    out = np.stack([restoration.richardson_lucy(a[..., c], psf(sigma), num_iter=iters) for c in range(3)], -1)
    return sk._u8(np.clip(out, 0, 1))

def usm(img, radius, amount):
    a = img.astype(np.float32) / 255
    soft = ndi.gaussian_filter(a, sigma=(radius, radius, 0))
    return sk._u8(np.clip(a + amount * (a - soft), 0, 1))

print("no fix:", round(np.mean([psnr(im, b) for im, (b, s) in zip(X, blurred)]), 2))
for it in [3, 8, 15]:
    print("richardson-lucy", it, "iters:", round(np.mean([psnr(im, rl(b, s, it)) for im, (b, s) in zip(X, blurred)]), 2))
for r, am in [(1, 0.5), (2, 0.5), (2, 1.0), (3, 1.0)]:
    print("unsharp radius", r, "amount", am, ":", round(np.mean([psnr(im, usm(b, r, am)) for im, (b, s) in zip(X, blurred)]), 2))