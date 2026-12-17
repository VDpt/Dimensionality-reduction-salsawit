"""
Assignment 4D: UMAP (Uniform Manifold Approximation and Projection)
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Salsawit Ristu
Idea   : UMAP preserves local structure and some global structure.

WHAT IS IT?
  UMAP is a NON-linear dimensionality-reduction method based on the manifold
  idea: high-dimensional data often lies on a lower-dimensional curved surface.
  It keeps close neighbours close (like t-SNE) and keeps more of the overall
  layout of clusters. Unlike t-SNE it is fast and has transform() for new data.

HOW IT WORKS
  1. Find the n_neighbors nearest neighbours of every point.
  2. Build a weighted ("fuzzy") neighbour graph in the high-D space.
  3. Create a starting layout in low-D.
  4. Optimise the layout so its graph matches the high-D graph (cross-entropy):
     neighbours attract, random non-neighbours repel.
  Main parameters: n_neighbors (local vs global), min_dist (how tight clumps are).

DATASET: Digits (1797 images, 64 features, 10 classes)
Install: pip install umap-learn
"""
import os
import time
import warnings
import numpy as np
import matplotlib.pyplot as plt
import umap
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---------------- 1. Load data ----------------
digits = load_digits()
X, y = digits.data, digits.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print("Original shape:", X.shape, "| train:", Xtr.shape, "| test:", Xte.shape)

# ---------------- 2. Fit UMAP on TRAIN, transform unseen TEST ----------------
t0 = time.time()
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
Ztr = reducer.fit_transform(Xtr)
Zte = reducer.transform(Xte)               # t-SNE cannot do this
print(f"UMAP fit finished in {time.time() - t0:.1f} s (includes one-off compile time)")

knn = KNeighborsClassifier(5).fit(Ztr, ytr)
print(f"k-NN accuracy on 2-D UMAP (train -> unseen test): {knn.score(Zte, yte):.4f}")
print(f"k-NN accuracy on original 64 features           : "
      f"{KNeighborsClassifier(5).fit(Xtr, ytr).score(Xte, yte):.4f}")

# ---------------- 3. Compare with PCA and t-SNE ----------------
t0 = time.time(); Zpca = PCA(2).fit_transform(Xtr); t_pca = time.time() - t0
t0 = time.time()
Ztsne = TSNE(2, perplexity=30, init="pca", learning_rate="auto",
             random_state=42).fit_transform(Xtr)
t_tsne = time.time() - t0
t0 = time.time(); Zumap = umap.UMAP(random_state=42).fit_transform(Xtr); t_umap = time.time() - t0
print(f"Time  PCA: {t_pca:.2f}s | t-SNE: {t_tsne:.2f}s | UMAP: {t_umap:.2f}s")

# ---------------- 4. Parameter study ----------------
grid = {}
for n in [5, 15, 50]:
    grid[("n_neighbors", n)] = umap.UMAP(n_neighbors=n, min_dist=0.1,
                                         random_state=42).fit_transform(X)
for md in [0.0, 0.8]:
    grid[("min_dist", md)] = umap.UMAP(n_neighbors=15, min_dist=md,
                                       random_state=42).fit_transform(X)
print("Parameter study finished.")


# ---------------- 5. Plots ----------------
def draw(ax, emb, labels, title):
    ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap="tab10", s=8)
    for dgt in range(10):
        cx, cy = np.median(emb[labels == dgt], axis=0)
        ax.text(cx, cy, str(dgt), fontsize=13, weight="bold",
                bbox=dict(boxstyle="round", fc="white", alpha=0.7, lw=0))
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])


fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
draw(ax[0], Zpca, ytr, "PCA")
draw(ax[1], Ztsne, ytr, "t-SNE")
draw(ax[2], Ztr, ytr, "UMAP")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "4D_umap_vs_others.png"), dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
draw(ax[0], Ztr, ytr, "UMAP: training data")
ax[1].scatter(Ztr[:, 0], Ztr[:, 1], c="lightgrey", s=6)
ax[1].scatter(Zte[:, 0], Zte[:, 1], c=yte, cmap="tab10", s=20, edgecolor="k", lw=0.3)
ax[1].set_title("Unseen test points placed in the same map")
ax[1].set_xticks([]); ax[1].set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(OUT, "4D_umap_transform.png"), dpi=150)

fig, ax = plt.subplots(1, 5, figsize=(24, 5))
for a, ((name, val), emb) in zip(ax, grid.items()):
    draw(a, emb, y, f"{name} = {val}")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "4D_umap_parameters.png"), dpi=150)
plt.show()
