"""
Leakage-Aware, Uncertainty-Aware U-Net for Breast Ultrasound (BUSI) Segmentation.

Design motivated by alphaXiv literature:
  - arXiv:2209.07193  "Rethinking the Unpretentious U-net..." (Chen et al.)
    Plain/moderately-modified U-Nets are strong; characterize the benchmark properly.
  - arXiv:1804.03999  "Attention U-Net: Learning Where to Look..." (Oktay et al.)
    Attention gates on skip connections.
  - arXiv:2508.17768  "Towards Trustworthy... MC Dropout..." (Musah et al.)
    BUSI contains duplicated images/masks -> train/val leakage; MC-Dropout
    uncertainty maps flag low-confidence regions.
  - arXiv:2510.07041  "U-Bench" variant benchmarking methodology.

Pipeline: de-duplicate BUSI (average-hash) -> leakage-safe split ->
train Plain U-Net + Attention U-Net -> per-class Dice/IoU ->
Monte Carlo Dropout uncertainty maps from the attention model.

Usage:
  python train_unet_busi.py --data-dir C:\\path\\to\\BUSI_root --out results
"""
import argparse, os, glob, hashlib, json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

IMG = 256
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)


# ---------------- data ----------------
def find_pairs(root):
    pairs = []
    for img in glob.glob(os.path.join(root, "**", "*.png"), recursive=True):
        if "_mask" in os.path.basename(img):
            continue
        mask = img[:-4] + "_mask.png"
        if os.path.exists(mask):
            cls = "malignant" if "malignant" in img.lower() else "benign"
            pairs.append((img, mask, cls))
    return pairs


def ahash(path, size=8):
    im = cv2.resize(cv2.imread(path, cv2.IMREAD_GRAYSCALE), (size, size))
    return (im > im.mean()).flatten()


def dedup(pairs, thresh=5):
    """Group near-duplicate images by average-hash; keep one per group."""
    hashes = [ahash(p[0]) for p in pairs]
    keep, groups = [], []
    for i, (p, h) in enumerate(zip(pairs, hashes)):
        dup_of = next((g for g in groups if np.sum(h != hashes[g[0]]) <= thresh), None)
        if dup_of is None:
            groups.append([i]); keep.append(p)
        else:
            dup_of.append(i)
    multi = [g for g in groups if len(g) > 1]
    return keep, multi


def load_arrays(pairs):
    X, Y, C = [], [], []
    for img, mask, cls in pairs:
        x = cv2.resize(cv2.imread(img, cv2.IMREAD_GRAYSCALE), (IMG, IMG)) / 255.0
        y = (cv2.resize(cv2.imread(mask, cv2.IMREAD_GRAYSCALE), (IMG, IMG)) > 127).astype("float32")
        X.append(x[..., None]); Y.append(y[..., None]); C.append(cls)
    return np.array(X, np.float32), np.array(Y, np.float32), np.array(C)


# ---------------- models ----------------
def conv_block(x, f, drop=0.0):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    return layers.Dropout(drop)(x) if drop > 0 else x


def attention_gate(g, x, f):
    """Additive attention gate (Oktay et al., arXiv:1804.03999)."""
    theta = layers.Conv2D(f, 1, padding="same")(x)
    phi = layers.Conv2D(f, 1, padding="same")(layers.UpSampling2D()(g)) \
        if g.shape[1] != x.shape[1] else layers.Conv2D(f, 1, padding="same")(g)
    act = layers.Activation("relu")(layers.Add()([theta, phi]))
    psi = layers.Conv2D(1, 1, padding="same")(act)
    alpha = layers.Activation("sigmoid")(psi)
    return layers.Multiply()([x, alpha])


def build_unet(attention=False, dropout=0.0):
    inp = layers.Input((IMG, IMG, 1))
    c1 = conv_block(inp, 64);           p1 = layers.MaxPool2D()(c1)
    c2 = conv_block(p1, 128);           p2 = layers.MaxPool2D()(c2)
    c3 = conv_block(p2, 256);           p3 = layers.MaxPool2D()(c3)
    c4 = conv_block(p3, 512);           p4 = layers.MaxPool2D()(c4)
    b = conv_block(p4, 1024, dropout)

    def skip(g_up_in, skip_feat, f):
        if attention:
            return attention_gate(g_up_in, skip_feat, f)
        return skip_feat

    u5 = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(b)
    c5 = conv_block(layers.Concatenate()([u5, skip(u5, c4, 512)]), 512, dropout)
    u6 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c5)
    c6 = conv_block(layers.Concatenate()([u6, skip(u6, c3, 256)]), 256, dropout)
    u7 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c6)
    c7 = conv_block(layers.Concatenate()([u7, skip(u7, c2, 128)]), 128, dropout)
    u8 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c7)
    c8 = conv_block(layers.Concatenate()([u8, skip(u8, c1, 64)]), 64)
    out = layers.Conv2D(1, 1, activation="sigmoid")(c8)
    return models.Model(inp, out)


def dice_coef(y_t, y_p):
    num = 2 * tf.reduce_sum(y_t * y_p) + 1e-6
    return num / (tf.reduce_sum(y_t) + tf.reduce_sum(y_p) + 1e-6)


def dice_loss(y_t, y_p):
    return 1 - dice_coef(y_t, y_p)


def iou(y_t, y_p):
    inter = tf.reduce_sum(y_t * y_p) + 1e-6
    union = tf.reduce_sum(y_t) + tf.reduce_sum(y_p) - inter
    return inter / union


def train_one(name, model, Xtr, Ytr, Xval, Yval, out, epochs=25):
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=dice_loss, metrics=[dice_coef, iou])
    cb = [tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
          tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)]
    hist = model.fit(Xtr, Ytr, validation_data=(Xval, Yval),
                     epochs=epochs, batch_size=8, callbacks=cb, verbose=1)
    model.save(os.path.join(out, f"{name}.h5"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="val")
    ax[0].legend(); ax[0].set_title(f"{name} loss")
    ax[1].plot(hist.history["dice_coef"], label="train"); ax[1].plot(hist.history["val_dice_coef"], label="val")
    ax[1].legend(); ax[1].set_title(f"{name} Dice")
    fig.savefig(os.path.join(out, f"{name}_curves.png")); plt.close(fig)
    return model


def evaluate(model, X, Y, C, tag):
    pred = (model.predict(X, verbose=0) > 0.5).astype("float32")
    res = {}
    for cls in ["all", "benign", "malignant"]:
        m = np.ones(len(X), bool) if cls == "all" else (C == cls)
        if m.sum() == 0: continue
        inter = np.sum(Y[m] * pred[m]); d = 2 * inter / (np.sum(Y[m]) + np.sum(pred[m]) + 1e-6)
        i = inter / (np.sum(Y[m]) + np.sum(pred[m]) - inter + 1e-6)
        res[cls] = {"dice": float(d), "iou": float(i), "n": int(m.sum())}
    print(tag, json.dumps(res, indent=1))
    return res, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("GPU:", tf.config.list_physical_devices("GPU"))

    pairs = find_pairs(a.data_dir)
    print(f"Pairs found: {len(pairs)}")
    pairs, dup_groups = dedup(pairs)
    print(f"After dedup: {len(pairs)} kept, {len(dup_groups)} duplicate groups removed")

    X, Y, C = load_arrays(pairs)
    Xtr, Xval, Ytr, Yval, Ctr, Cval = train_test_split(
        X, Y, C, test_size=0.2, random_state=SEED, stratify=C)
    print("train", Xtr.shape, "val", Xval.shape)

    results = {}
    plain = train_one("unet_plain", build_unet(False), Xtr, Ytr, Xval, Yval, a.out, a.epochs)
    results["plain_unet"], pred_p = evaluate(plain, Xval, Yval, Cval, "PLAIN")

    attn = build_unet(True, dropout=0.2)   # dropout kept for MC-Dropout inference
    attn = train_one("unet_attention", attn, Xtr, Ytr, Xval, Yval, a.out, a.epochs)
    results["attention_unet"], pred_a = evaluate(attn, Xval, Yval, Cval, "ATTENTION")

    # Monte Carlo Dropout uncertainty (T stochastic forward passes)
    T = 30
    samples = np.stack([attn(Xval[:12], training=True).numpy() for _ in range(T)])
    unc = samples.std(axis=0)
    mean_pred = (samples.mean(axis=0) > 0.5).astype("float32")
    results["mc_dropout_uncertainty_mean"] = float(unc.mean())
    fig, ax = plt.subplots(4, 6, figsize=(18, 12))
    for i in range(6):
        ax[0, i].imshow(Xval[i, :, :, 0], cmap="gray"); ax[0, i].set_title("Input"); ax[0, i].axis("off")
        ax[1, i].imshow(Yval[i, :, :, 0], cmap="gray"); ax[1, i].set_title("True mask"); ax[1, i].axis("off")
        ax[2, i].imshow(mean_pred[i, :, :, 0], cmap="gray"); ax[2, i].set_title("MC mean pred"); ax[2, i].axis("off")
        im = ax[3, i].imshow(unc[i, :, :, 0], cmap="hot"); ax[3, i].set_title("Uncertainty"); ax[3, i].axis("off")
    fig.colorbar(im, ax=ax[3].tolist(), shrink=0.6)
    fig.savefig(os.path.join(out_path(a.out, "predictions_uncertainty.png"))); plt.close(fig)

    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump({"duplicates_removed_groups": len(dup_groups),
                   "kept_pairs": len(pairs), "models": results}, f, indent=1)
    print("DONE ->", a.out)


def out_path(out, name):
    return os.path.join(out, name)


if __name__ == "__main__":
    main()
