"""
Assignment 4E: Autoencoder
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Salsawit Ristu
Idea   : An autoencoder learns compressed representations using a neural network.

WHAT IS IT?
  An autoencoder is a neural network trained to copy its input to its output
  through a narrow bottleneck layer. The bottleneck (latent code) is a
  compressed, non-linear representation of the data. After training, the
  encoder alone is used for dimensionality reduction. No labels are needed.

HOW IT WORKS
  1. Encoder: input (64) -> hidden layers -> bottleneck (k < 64).
  2. Decoder: bottleneck -> hidden layers -> output (64).
  3. Loss = reconstruction error (mean squared error) between input and output.
  4. Train with back-propagation (Adam) until validation loss stops improving.
  5. Use encoder.predict(X) as the new low-dimensional features.

DATASET: Digits (1797 images, 64 pixels scaled to 0..1)
Install: pip install tensorflow
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
keras.utils.set_random_seed(42)

# ---------------- 1. Load data ----------------
digits = load_digits()
X, y = digits.data / 16.0, digits.target          # scale pixels to 0..1
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print("Original shape:", X.shape, "| train:", Xtr.shape, "| test:", Xte.shape)


# ---------------- 2. Build the autoencoder ----------------
def build(latent_dim):
    inp = keras.Input(shape=(64,))
    h = layers.Dense(48, activation="relu")(inp)
    h = layers.Dense(32, activation="relu")(h)
    z = layers.Dense(latent_dim, activation="relu" if latent_dim > 2 else "linear")(h)
    h = layers.Dense(32, activation="relu")(z)
    h = layers.Dense(48, activation="relu")(h)
    out = layers.Dense(64, activation="sigmoid")(h)
    ae = keras.Model(inp, out)
    enc = keras.Model(inp, z)
    ae.compile(optimizer="adam", loss="mse")
    return ae, enc


def train(latent_dim):
    ae, enc = build(latent_dim)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=12,
                                         restore_best_weights=True)
    hist = ae.fit(Xtr, Xtr, epochs=150, batch_size=32, validation_split=0.15,
                  callbacks=[stop], verbose=0)          # target = the input itself
    return ae, enc, hist


# ---------------- 3. Train with a 16-D bottleneck ----------------
ae16, enc16, hist = train(16)
recon = ae16.predict(Xte, verbose=0)
ae_mse = np.mean((Xte - recon) ** 2)
print(f"Trained for {len(hist.history['loss'])} epochs | test reconstruction MSE = {ae_mse:.5f}")

# ---------------- 4. Compare with PCA at the same size ----------------
pca16 = PCA(16).fit(Xtr)
pca_mse = np.mean((Xte - pca16.inverse_transform(pca16.transform(Xte))) ** 2)
print(f"PCA (16 comps) reconstruction MSE = {pca_mse:.5f}  (lower is better)")

# ---------------- 5. Encoder features for classification ----------------
Ztr, Zte = enc16.predict(Xtr, verbose=0), enc16.predict(Xte, verbose=0)
print(f"k-NN accuracy, original 64 features    : "
      f"{KNeighborsClassifier(5).fit(Xtr, ytr).score(Xte, yte):.4f}")
print(f"k-NN accuracy, 16 autoencoder features : "
      f"{KNeighborsClassifier(5).fit(Ztr, ytr).score(Zte, yte):.4f}")

# ---------------- 6. 2-D bottleneck for visualisation ----------------
ae2, enc2, _ = train(2)
Z2 = enc2.predict(Xte, verbose=0)

# ---------------- 7. Plots ----------------
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
ax[0].plot(hist.history["loss"], label="train")
ax[0].plot(hist.history["val_loss"], label="validation")
ax[0].set_title("Learning curve (16-D bottleneck)")
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("MSE"); ax[0].legend()

n = 8
strip = np.vstack([np.hstack([Xte[i].reshape(8, 8) for i in range(n)]),
                   np.hstack([recon[i].reshape(8, 8) for i in range(n)])])
ax[1].imshow(strip, cmap="gray_r")
ax[1].set_title("Top: original | Bottom: reconstructed from 16 numbers")
ax[1].axis("off")

sc = ax[2].scatter(Z2[:, 0], Z2[:, 1], c=yte, cmap="tab10", s=15)
ax[2].set_title("2-D latent space of the autoencoder")
ax[2].set_xlabel("latent 1"); ax[2].set_ylabel("latent 2")
fig.colorbar(sc, ax=ax[2], label="digit")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "4E_autoencoder.png"), dpi=150)
plt.show()
