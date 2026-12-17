"""
Assignment 4A: Principal Component Analysis (PCA)
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Salsawit Ristu
Idea   : PCA preserves maximum variance.

WHAT IS IT?
  PCA is an unsupervised, linear feature-EXTRACTION method. It builds new
  features (principal components) that are linear combinations of the original
  ones. PC1 points in the direction of the largest variance, PC2 is the next
  largest direction and is orthogonal to PC1, and so on.

HOW IT WORKS
  1. Standardize the data (mean 0, std 1).
  2. Compute the covariance matrix.
  3. Compute its eigenvectors (directions) and eigenvalues (variance).
  4. Sort by eigenvalue, keep the top k eigenvectors.
  5. Project the data onto them:  Z = X_std @ W_k

DATASET: Wine (178 samples, 13 chemical features, 3 wine classes)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---------------- 1. Load data ----------------
wine = load_wine()
X, y = wine.data, wine.target
print("Original shape:", X.shape)

X_std = StandardScaler().fit_transform(X)

# ---------------- 2. PCA from scratch (to show HOW it works) ----------------
cov = np.cov(X_std, rowvar=False)
eig_vals, eig_vecs = np.linalg.eigh(cov)
order = np.argsort(eig_vals)[::-1]
eig_vals, eig_vecs = eig_vals[order], eig_vecs[:, order]
X_manual = X_std @ eig_vecs[:, :2]
print("Manual PCA  - variance explained by PC1, PC2:",
      np.round(eig_vals[:2] / eig_vals.sum(), 4))

# ---------------- 3. PCA with scikit-learn ----------------
pca2 = PCA(n_components=2)
X_pca2 = pca2.fit_transform(X_std)
print("sklearn PCA - variance explained by PC1, PC2:",
      np.round(pca2.explained_variance_ratio_, 4))
print("Manual result equals sklearn (up to sign):",
      np.allclose(np.abs(X_manual), np.abs(X_pca2), atol=1e-6))

# ---------------- 4. How many components? (95% variance) ----------------
pca_full = PCA().fit(X_std)
cum = np.cumsum(pca_full.explained_variance_ratio_)
k95 = int(np.argmax(cum >= 0.95) + 1)
print(f"Components needed to keep 95% variance: {k95} (from {X.shape[1]})")

# ---------------- 5. Effect on a classifier (no data leakage: pipeline) ----------------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


def acc(n_components=None):
    steps = [StandardScaler()]
    if n_components:
        steps.append(PCA(n_components=n_components))
    steps.append(LogisticRegression(max_iter=2000))
    return make_pipeline(*steps).fit(Xtr, ytr).score(Xte, yte)


print(f"Accuracy with all 13 features   : {acc():.4f}")
print(f"Accuracy with {k95} PCA components: {acc(k95):.4f}")
print(f"Accuracy with 2 PCA components  : {acc(2):.4f}")

# ---------------- 6. Plots ----------------
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for cls, col in zip(range(3), ["tab:red", "tab:green", "tab:blue"]):
    ax[0].scatter(X_pca2[y == cls, 0], X_pca2[y == cls, 1], c=col, s=40,
                  edgecolor="k", label=str(wine.target_names[cls]))
ax[0].set_title("PCA: wine projected to 2D")
ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[0].legend()

ax[1].plot(range(1, 14), cum, marker="o")
ax[1].axhline(0.95, color="r", ls="--", label="95% variance")
ax[1].axvline(k95, color="g", ls="--", label=f"k = {k95}")
ax[1].set_title("Cumulative explained variance")
ax[1].set_xlabel("Number of components"); ax[1].set_ylabel("Cumulative variance")
ax[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "4A_pca.png"), dpi=150)
plt.show()
