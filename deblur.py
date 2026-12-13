import numpy as np, main as sk
X = np.load("skyclean_small.npz")["X"][::20]          # 100 images
rng = np.random.default_rng(0)
blurred = [sk.degrade_blur(im, rng) for im in X]
base = np.mean([sk.peak_signal_noise_ratio(im, b, data_range=255) for im, (b, _) in zip(X, blurred)])
print("no fix:", round(base, 2))
for bal in [0.1, 0.3, 1, 3, 10]:
    sk.WIENER_BALANCE = bal
    p = np.mean([sk.peak_signal_noise_ratio(im, sk.deblur(b, s), data_range=255)
                 for im, (b, s) in zip(X, blurred)])
    print("balance", bal, "->", round(p, 2))