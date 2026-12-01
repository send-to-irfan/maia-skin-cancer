"""Binary segmentation trainer (U-Net family): Dice+BCE loss, EMA, flip TTA, group-aware split."""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from . import metrics as M
from . import plots
from .data import holdout, load_df, make_folds, make_loader
from .models import build_seg, ema_wrap
from .utils import get_device, save_json, seed_everything


class DiceBCE(nn.Module):
    def forward(self, o, y):
        bce = nn.functional.binary_cross_entropy_with_logits(o, y)
        p = o.sigmoid()
        inter = (p * y).sum((1, 2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        return bce + dice.mean()


@torch.no_grad()
def predict(model, loader, cfg, device):
    model.eval(); P, Y, X = [], [], []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device.type, enabled=cfg["train"]["amp"] and device.type == "cuda"):
            p = model(x).float().sigmoid()
            if cfg["train"]["tta"]:
                p = (p + torch.flip(model(torch.flip(x, [3])).float().sigmoid(), [3])) / 2
        P.append(p.cpu()); Y.append(y)
        if len(X) < 1:
            X.append(x.cpu())
    return torch.cat(P).numpy(), torch.cat(Y).numpy(), X[0]


def run_seg(cfg):
    seed_everything(cfg["seed"])
    device = get_device(); t = cfg["train"]
    out = Path(cfg["output_dir"]) / cfg["name"]; out.mkdir(parents=True, exist_ok=True)
    df, _ = load_df(cfg)
    tv, te = holdout(df, cfg)
    tr, va = make_folds(tv, {**cfg, "train": {**t, "folds": 1}})[0]
    print(f"{cfg['name']}: train={len(tr)} val={len(va)} test={len(te)} (split by patient)")
    model = build_seg(cfg).to(device); ema = ema_wrap(model, t["ema"])
    tl, vl, tel = make_loader(tr, cfg, True), make_loader(va, cfg, False), make_loader(te, cfg, False)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    total, warm = t["epochs"] * len(tl), max(1, t["warmup_epochs"] * len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=t["amp"] and device.type == "cuda")
    crit, best, bad, hist, ckpt = DiceBCE(), -1, 0, [], out / "best.pt"
    for ep in range(1, t["epochs"] + 1):
        model.train(); tot = n = 0
        for x, y in tqdm(tl, desc=f"ep{ep}", leave=False):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, enabled=t["amp"] and device.type == "cuda"):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step()
            if ema is not None:
                ema.update(model)
            tot += loss.item() * x.size(0); n += x.size(0)
        em = ema.module if ema is not None else model
        p, y, _ = predict(em, vl, cfg, device)
        d, _ = M.seg_scores(p, y)
        hist.append({"epoch": ep, "train_loss": tot / n, "val_dice": float(d.mean())})
        print(f"ep{ep} loss={tot/n:.4f} val_dice={d.mean():.4f}")
        if d.mean() > best:
            best, bad = d.mean(), 0; torch.save(em.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= t["patience"]:
                break
    em = ema.module if ema is not None else model
    em.load_state_dict(torch.load(ckpt, map_location=device))
    p, y, x0 = predict(em, tel, cfg, device)
    dice, iou = M.seg_scores(p, y)
    has = y.sum((1, 2, 3)) > 0  # Dice on slices that actually contain tumour
    res = {"name": cfg["name"], "task": "segmentation", "model": f"{cfg['model']['arch']}-{cfg['model']['encoder']}",
           "img_size": cfg["data"]["img_size"], "n_test": len(te), "val_best": [float(best)],
           "test": {"dice": float(dice.mean()), "iou": float(iou.mean()),
                    "dice_tumour_slices": float(dice[has].mean()) if has.any() else None, "n": len(te)}}
    plots.curves(hist, out / "curves.png")
    _overlay(x0, y, p, out / "predictions.png")
    save_json({"history": [hist], **res}, out / "metrics.json")
    print("TEST:", res["test"])
    return res


def _overlay(x, y, p, path, k=6):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    k = min(k, len(x))
    fig, ax = plt.subplots(3, k, figsize=(2.2 * k, 6.6))
    ax = np.atleast_2d(ax).reshape(3, k)
    for i in range(k):
        im = np.clip(x[i].numpy().transpose(1, 2, 0) * std + mean, 0, 1)
        ax[0, i].imshow(im); ax[1, i].imshow(y[i, 0], cmap="gray"); ax[2, i].imshow(p[i, 0] > 0.5, cmap="gray")
        for r in range(3):
            ax[r, i].axis("off")
    for r, t in enumerate(["image", "ground truth", "prediction"]):
        ax[r, 0].set_title(t, fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
