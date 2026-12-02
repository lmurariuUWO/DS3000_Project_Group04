"""Run the CNN on a Raspberry Pi using NumPy only, and compare with the laptop"""
import os
import resource
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

p = dict(np.load("cnn_pi_deploy.npz", allow_pickle=True))   # read everything into memory once
X, y, laptop_preds = p["X"], p["y"], p["laptop_preds"]


def conv3x3(x, W, b):
    """3x3 convolution with padding 1, x is (C_in, H, W) and W is (C_out, C_in, 3, 3)"""
    c_in, h, w = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    patches = sliding_window_view(xp, (3, 3), axis=(1, 2))          # (C_in, H, W, 3, 3)
    patches = patches.transpose(1, 2, 0, 3, 4).reshape(h * w, -1)    # (H*W, C_in*9)
    out = patches @ W.reshape(W.shape[0], -1).T + b                  # (H*W, C_out)
    return out.T.reshape(W.shape[0], h, w)


def maxpool2(x):
    c, h, w = x.shape
    return x.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))


def cnn_predict(flat_pixels):
    x = (flat_pixels - p["mean"]) / p["scale"]                    # same standardization as the notebook
    x = x.reshape(32, 32, 3).transpose(2, 0, 1)                   # (3, 32, 32), channels first
    x = maxpool2(np.maximum(0, conv3x3(x, p["c1w"], p["c1b"])))   # conv -> ReLU -> pool: 16x16
    x = maxpool2(np.maximum(0, conv3x3(x, p["c2w"], p["c2b"])))   # conv -> ReLU -> pool: 8x8
    x = x.reshape(-1)
    x = np.maximum(0, p["f1w"] @ x + p["f1b"])                    # dense layer + ReLU
    return int(np.argmax(p["f2w"] @ x + p["f2b"]))                # class with the highest score


cnn_predict(X[0])                                                  # warm-up run

start = time.perf_counter()
pi_preds = np.array([cnn_predict(x) for x in X])
ms_per_image = 1000 * (time.perf_counter() - start) / len(X)

print(f"Images: {len(X)}")
print(f"Accuracy on Pi: {(pi_preds == y).mean():.4f}")
print(f"Predictions identical to laptop: {(pi_preds == laptop_preds).mean() * 100:.1f}%")
print(f"Latency: {ms_per_image:.3f} ms per image")
print(f"Peak memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MB")
print(f"Model file size: {os.path.getsize('cnn_pi_deploy.npz') / 1e6:.1f} MB")
