from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def confusion(cm, classes, path, title=""):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 3, 1.0 * len(classes) + 2.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), [str(c) for c in classes], rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), [str(c) for c in classes])
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def curves(history, path):
    if not history:
        return
    keys = [k for k in history[0] if k != "epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for k in keys:
        ax = axes[0] if "loss" in k else axes[1]
        ax.plot([h["epoch"] for h in history], [h[k] for h in history], label=k)
    axes[0].set_title("loss"); axes[1].set_title("metrics")
    for ax in axes:
        ax.legend(); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def roc(y, probs, classes, path):
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    if len(classes) == 2:
        f, t, _ = roc_curve(y, probs[:, 1]); ax.plot(f, t)
    else:
        for i, c in enumerate(classes):
            f, t, _ = roc_curve((np.array(y) == i).astype(int), probs[:, i]); ax.plot(f, t, label=str(c))
        ax.legend(fontsize=7)
    ax.plot([0, 1], [0, 1], "k--", lw=.5); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
