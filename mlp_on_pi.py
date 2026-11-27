"""Run the Stage 2 MLP on a Raspberry Pi using NumPy only, and compare with the laptop."""
import os
import resource
import time

import numpy as np

m = dict(np.load("mlp_pi_deploy.npz", allow_pickle=True))   # read everything into memory once
X, y, laptop_preds = m["X"], m["y"], m["laptop_preds"]


def predict(x):
    x = (x - m["mean"]) / m["scale"]                   # same standardization as the notebook
    h = np.maximum(0, x @ m["W1"].T + m["b1"])         # hidden layer + ReLU
    return (h @ m["W2"].T + m["b2"]).argmax(axis=-1)   # class with the highest score


predict(X[:1])                                          # warm-up run

start = time.perf_counter()
pi_preds = np.array([predict(x) for x in X])            # one image at a time, like real use
ms_per_image = 1000 * (time.perf_counter() - start) / len(X)

print(f"Images: {len(X)}")
print(f"Accuracy on Pi: {(pi_preds == y).mean():.4f}")
print(f"Predictions identical to laptop: {(pi_preds == laptop_preds).mean() * 100:.1f}%")
print(f"Latency: {ms_per_image:.3f} ms per image")
print(f"Peak memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MB")
print(f"Model file size: {os.path.getsize('mlp_pi_deploy.npz') / 1e6:.1f} MB")
