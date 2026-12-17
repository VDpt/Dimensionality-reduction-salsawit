# Chapter 4 – Unsupervised Learning (Part II): Dimensionality Reduction

**Author:** Salsawit Ristu
**Course:** Fundamentals of Machine Learning
**Department:** Software Engineering, Informatics College
**Institution:** Wollo University, Kombolcha Institute of Technology

Individual assignment on Dimensionality Reduction. Each script explains what the
algorithm is, how it works, and demonstrates it in Python. Every script prints its
results and saves its plots into a `results/` folder.

## Files

| File | Algorithm | Main idea | Dataset |
|---|---|---|---|
| `4A_pca.py` | PCA | Preserves maximum variance | Wine |
| `4B_lda.py` | LDA | Maximizes class separation | Wine |
| `4C_tsne.py` | t-SNE | Preserves local similarities for visualization | Digits |
| `4D_umap.py` | UMAP | Preserves local structure and some global structure | Digits |
| `4E_autoencoder.py` | Autoencoder | Learns compressed representations with a neural network | Digits |
| `4F_ica.py` | ICA | Separates statistically independent components | Synthetic signals |

Related notebook for items 1–3 of the assignment (what dimensionality reduction is,
how it works, feature selection): `00_Intro_and_Feature_Selection.ipynb`.

## Requirements

Python 3.9+ and:

```bash
pip install numpy scipy matplotlib scikit-learn umap-learn tensorflow
```

`umap-learn` is needed only for 4D and `tensorflow` only for 4E.
All datasets are built into scikit-learn, so nothing needs to be downloaded.

## How to run

```bash
python 4A_pca.py
python 4B_lda.py
python 4C_tsne.py
python 4D_umap.py
python 4E_autoencoder.py
python 4F_ica.py
```

Plots are saved in `results/` (and also shown on screen). Note that 4D and 4E
take a minute or two. Results from t-SNE, UMAP and the autoencoder can differ slightly
between machines because they involve randomness.

## Summary of results

- **PCA:** 10 of 13 components keep 95% of the variance; 2 components already separate the wine classes.
- **LDA:** at most C−1 = 2 components for 3 classes; separates the classes better than PCA.
- **t-SNE:** forms clear digit clusters (k-NN accuracy 0.98 vs 0.60 for PCA in 2-D), but cannot transform new data.
- **UMAP:** similar clusters, faster, and can transform unseen data.
- **Autoencoder:** compresses 64 pixels to 16 numbers with a small drop in accuracy.
- **ICA:** recovers the sine, square and saw-tooth sources (correlation about 1.0), while PCA leaves them mixed.
