"""Grad-CAM grid for classification models (explainability is a MAIA-relevant skill)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import MEAN, STD, ImgDS


def _target_layer(model):
    for attr in ("stages", "blocks", "layer4", "features"):
        if hasattr(model, attr):
            seq = getattr(model, attr)
            return [seq[-1]]
    raise RuntimeError("no known target layer")


def gradcam_grid(model, df, cfg, classes, path, device):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    n = min(cfg["explain"]["n_images"], len(df))
    sub = df.sample(n=n, random_state=cfg["seed"])
    ds = ImgDS(sub, cfg, False)
    model.eval().to(device)
    cam = GradCAM(model=model, target_layers=_target_layer(model))
    fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 4.8))
    ax = np.atleast_2d(ax).reshape(2, n)
    for i in range(n):
        x, y = ds[i]
        inp = x.unsqueeze(0).to(device)
        with torch.no_grad():
            o = model(inp)
        pred = int(o.argmax(1)) if cfg["task"] == "classification" else 0
        g = cam(input_tensor=inp, targets=[_T(pred)])[0]
        rgb = np.clip(x.numpy().transpose(1, 2, 0) * np.array(STD) + np.array(MEAN), 0, 1).astype(np.float32)
        ax[0, i].imshow(rgb); ax[1, i].imshow(show_cam_on_image(rgb, g, use_rgb=True))
        lab = classes[int(y)] if cfg["task"] == "classification" else f"grade {int(y)}"
        pl = classes[pred] if cfg["task"] == "classification" else f"{o.item():.1f}"
        ax[0, i].set_title(f"true:{lab}\npred:{pl}", fontsize=7)
        ax[0, i].axis("off"); ax[1, i].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


class _T:
    def __init__(self, c): self.c = c
    def __call__(self, out): return out[self.c] if out.ndim == 1 else out[:, self.c]
