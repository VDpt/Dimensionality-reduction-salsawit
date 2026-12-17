"""
Assignment 4B: Linear Discriminant Analysis (LDA)
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Salsawit Ristu
Idea   : LDA maximizes class separation.

WHAT IS IT?
  LDA is a supervised, linear dimensionality-reduction method. It uses the
  class labels to find axes on which the class means are far apart (large
  between-class scatter) and each class is tight (small within-class scatter).
  With C classes it gives at most C-1 components.

HOW IT WORKS
  1. Compute the mean vector of every class.
  2. Within-class scatter  S_W = sum over classes of (x - mu_c)(x - mu_c)^T
  3. Between-class scatter S_B = sum of n_c (mu_c - mu)(mu_c - mu)^T
  4. Solve the eigenproblem of inverse(S_W) @ S_B.
  5. Keep the top eigenvectors (at most C-1) and project:  Z = X @ W

DATASET: Wine (178 samples, 13 features, 3 classes -> max 2 components)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---------------- 1. Load and split data ----------------
wine = load_wine()
X, y = wine.data, wine.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
scaler = StandardScaler().fit(Xtr)          # fit on training data only
Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
print("Train:", Xtr.shape, "Test:", Xte.shape, "| classes:", len(np.unique(y)))

# ---------------- 2. LDA from scratch ----------------
d = Xtr.shape[1]
overall_mean = Xtr.mean(axis=0)
S_W = np.zeros((d, d))
S_B = np.zeros((d, d))
for c in np.unique(ytr):
    Xc = Xtr[ytr == c]
    mu_c = Xc.mean(axis=0)
    S_W += (Xc - mu_c).T @ (Xc - mu_c)
    diff = (mu_c - overall_mean).reshape(-1, 1)
    S_B += Xc.shape[0] * (diff @ diff.T)

eig_vals, eig_vecs = np.linalg.eig(np.linalg.pinv(S_W) @ S_B)
eig_vals, eig_vecs = eig_vals.real, eig_vecs.real
order = np.argsort(eig_vals)[::-1]
W = eig_vecs[:, order][:, :2]
Z_manual = Xtr @ W
print("Manual LDA - top eigenvalues:", np.round(eig_vals[order][:3], 4),
      "(only C-1 = 2 are non-zero)")

# ---------------- 3. LDA with scikit-learn ----------------
lda = LinearDiscriminantAnalysis(n_components=2)
Ztr_lda = lda.fit_transform(Xtr, ytr)
Zte_lda = lda.transform(Xte)
print("sklearn LDA - explained variance ratio:",
      np.round(lda.explained_variance_ratio_, 4))
for i in range(2):
    r = abs(np.corrcoef(Z_manual[:, i], Ztr_lda[:, i])[0, 1])
    print(f"|correlation| manual LD{i + 1} vs sklearn LD{i + 1}: {r:.4f}")

# ---------------- 4. LDA vs PCA (both reduce to 2D) ----------------
pca = PCA(n_components=2).fit(Xtr)
Ztr_pca, Zte_pca = pca.transform(Xtr), pca.transform(Xte)


def knn_acc(Ztr, Zte):
    return KNeighborsClassifier(5).fit(Ztr, ytr).score(Zte, yte)


print(f"k-NN accuracy, all 13 features : {knn_acc(Xtr, Xte):.4f}")
print(f"k-NN accuracy, 2 PCA components: {knn_acc(Ztr_pca, Zte_pca):.4f}")
print(f"k-NN accuracy, 2 LDA components: {knn_acc(Ztr_lda, Zte_lda):.4f}")

# ---------------- 5. Plots ----------------
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
cols = ["tab:red", "tab:green", "tab:blue"]
for a, Z, title, lab in [(ax[0], Ztr_pca, "PCA (unsupervised)", "PC"),
                         (ax[1], Ztr_lda, "LDA (supervised)", "LD")]:
    for cls in range(3):
        a.scatter(Z[ytr == cls, 0], Z[ytr == cls, 1], c=cols[cls], s=45,
                  edgecolor="k", label=str(wine.target_names[cls]))
    a.set_title(title); a.set_xlabel(lab + "1"); a.set_ylabel(lab + "2"); a.legend()
plt.suptitle("Wine (training set): LDA separates the classes better")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "4B_lda.png"), dpi=150)
plt.show()
