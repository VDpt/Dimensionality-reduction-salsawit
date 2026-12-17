"""
Assignment 4F: Independent Component Analysis (ICA)
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Salsawit Ristu
Idea   : ICA separates statistically independent components.

WHAT IS IT?
  ICA is an unsupervised, linear method for blind source separation. Given
  only MIXED signals X = S @ A.T it recovers the hidden independent SOURCES S
  (the "cocktail party problem": several voices, several microphones).
  PCA only makes components uncorrelated; ICA makes them independent.

HOW IT WORKS
  1. Centre the data.
  2. Whiten it (uncorrelated, unit variance) - only a rotation is left.
  3. Find the rotation that makes each component as NON-Gaussian as possible
     (a mixture of signals is more Gaussian than the signals themselves).
  4. FastICA does this with a fast fixed-point iteration.
  Limits: sources must be non-Gaussian; order, sign and scale are not recoverable.

DATASET: three synthetic signals (sine, square wave, saw-tooth) mixed together
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA, PCA

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
rng = np.random.RandomState(0)

# ---------------- 1. Create independent sources and mix them ----------------
n = 2000
t = np.linspace(0, 8, n)
S = np.c_[np.sin(2 * t), np.sign(np.sin(3 * t)), signal.sawtooth(2 * np.pi * t)]
S += 0.2 * rng.normal(size=S.shape)
S /= S.std(axis=0)

A = np.array([[1.0, 1.0, 1.0],
              [0.5, 2.0, 1.0],
              [1.5, 1.0, 2.0]])               # mixing matrix (unknown to ICA)
X = S @ A.T
print("Sources:", S.shape, "| mixtures:", X.shape)

# ---------------- 2. Why it works: mixtures are more Gaussian ----------------
print("Excess kurtosis of sources :", np.round(kurtosis(S, axis=0), 2))
print("Excess kurtosis of mixtures:", np.round(kurtosis(X, axis=0), 2),
      "(closer to 0 = more Gaussian)")

# ---------------- 3. ICA and PCA ----------------
ica = FastICA(n_components=3, whiten="unit-variance", random_state=0,
              max_iter=1000, tol=1e-5)
S_ica = ica.fit_transform(X)
S_pca = PCA(n_components=3, whiten=True).fit_transform(X)
print("FastICA converged in", ica.n_iter_, "iterations")


# ---------------- 4. How well were the sources recovered? ----------------
def best_match(est):
    C = np.abs(np.corrcoef(S.T, est.T)[:3, 3:])     # |corr| true vs estimated
    return C.max(axis=1)


names = ["sine", "square", "saw-tooth"]
r_ica, r_pca = best_match(S_ica), best_match(S_pca)
print("\nBest |correlation| with each true source")
print(f"{'source':<10}{'ICA':>8}{'PCA':>8}")
for nme, a, b in zip(names, r_ica, r_pca):
    print(f"{nme:<10}{a:>8.3f}{b:>8.3f}")

# ---------------- 5. Plots ----------------
fig, ax = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
for a, data, title, col in zip(ax, [S, X, S_ica, S_pca],
                               ["True sources (hidden)", "Observed mixtures",
                                "ICA recovered sources", "PCA components (still mixed)"],
                               ["tab:blue", "tab:red", "tab:green", "tab:purple"]):
    for i in range(3):
        a.plot(t, data[:, i], lw=1, color=col, alpha=[1, 0.75, 0.5][i])
    a.set_title(title, loc="left")
ax[-1].set_xlabel("time")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "4F_ica.png"), dpi=150)
plt.show()
