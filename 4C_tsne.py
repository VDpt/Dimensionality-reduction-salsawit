"""
Assignment 4C: t-SNE (t-Distributed Stochastic Neighbor Embedding)
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Salsawit Ristu
Idea   : t-SNE preserves local similarities for visualization.

WHAT IS IT?
  t-SNE is an unsupervised, NON-linear method made for visualizing
  high-dimensional data in 2D/3D. Points that are neighbours in the original
  space stay neighbours in the map, so similar samples form clusters.
  Distances BETWEEN clusters are not reliable. It is a picture, not a model.

HOW IT WORKS
  1. Turn high-D distances into neighbour probabilities P with a Gaussian
     (the bandwidth is set by the 'perplexity').
  2. Place the points randomly (or with PCA) in 2D.
  3. Turn 2D distances into probabilities Q with a heavy-tailed Student-t.
  4. Move the 2D points by gradient descent to minimise KL(P || Q).
  5. Repeat until convergence.

DATASET: Digits (1797 images of 8x8 = 64 pixel features, 10 classes)
"""
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---------------- 1. Load data ----------------
digits = load_digits()
X, y = digits.data, digits.target
print("Original shape:", X.shape)

# ---------------- 2. PCA baseline (linear) ----------------
X_pca = PCA(n_components=2, random_state=42).fit_transform(X)

# ---------------- 3. t-SNE (perplexity = 30) ----------------
t0 = time.time()
tsne = TSNE(n_components=2, perplexity=30, init="pca",
            learning_rate="auto", random_state=42)
X_tsne = tsne.fit_transform(X)
print(f"t-SNE finished in {time.time() - t0:.1f} s | final KL divergence = {tsne.kl_divergence_:.4f}")

# ---------------- 4. Effect of perplexity ----------------
perplexities = [5, 30, 50]
embeddings = {}
for p in perplexities:
    embeddings[p] = TSNE(n_components=2, perplexity=p, init="pca",
                         learning_rate="auto", random_state=42).fit_transform(X)
    print(f"perplexity {p:>2} done")

# ---------------- 5. Is local structure preserved? (k-NN diagnostic) ----------------
knn = KNeighborsClassifier(5)
print(f"k-NN CV accuracy, original 64-D : {cross_val_score(knn, X, y, cv=5).mean():.4f}")
print(f"k-NN CV accuracy, PCA 2-D       : {cross_val_score(knn, X_pca, y, cv=5).mean():.4f}")
print(f"k-NN CV accuracy, t-SNE 2-D     : {cross_val_score(knn, X_tsne, y, cv=5).mean():.4f}")
print("Note: t-SNE has no transform() for new data, so the map must be recomputed.")


# ---------------- 6. Plots ----------------
def draw(ax, emb, title):
    ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab10", s=8)
    for dgt in range(10):
        cx, cy = np.median(emb[y == dgt], axis=0)
        ax.text(cx, cy, str(dgt), fontsize=13, weight="bold",
                bbox=dict(boxstyle="round", fc="white", alpha=0.7, lw=0))
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])


fig, ax = plt.subplots(1, 2, figsize=(14, 6))
draw(ax[0], X_pca, "PCA (linear): digits overlap")
draw(ax[1], X_tsne, "t-SNE (perplexity 30): clear clusters")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "4C_tsne.png"), dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
for a, p in zip(ax, perplexities):
    draw(a, embeddings[p], f"perplexity = {p}")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "4C_tsne_perplexity.png"), dpi=150)
plt.show()
