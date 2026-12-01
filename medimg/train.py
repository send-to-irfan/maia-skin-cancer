"""Classification / ordinal-regression trainer with AMP, EMA, mixup, TTA, k-fold ensembling."""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from . import metrics as M
from . import plots
from .data import holdout, load_df, make_folds, make_loader
from .models import build_model, ema_wrap
from .utils import get_device, save_json, seed_everything


@torch.no_grad()
def predict(model, loader, cfg, device):
    """Returns softmax probs (classification) or raw values (regression). TTA = flips."""
    model.eval()
    outs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        views = [x]
        if cfg["train"]["tta"]:
            views.append(torch.flip(x, [3]))
            if cfg["aug"]["vflip"]:
                views.append(torch.flip(x, [2]))
        acc = 0
        for v in views:
            with torch.autocast(device.type, enabled=cfg["train"]["amp"] and device.type == "cuda"):
                o = model(v).float()
            acc = acc + (o.softmax(1) if cfg["task"] == "classification" else o.squeeze(1))
        outs.append((acc / len(views)).cpu())
    return torch.cat(outs).numpy()


def _score(cfg, y, p, classes):
    if cfg["task"] == "classification":
        return M.cls_metrics(y, p, classes)["macro_f1"]
    return M.qwk(y, p)


def fit(cfg, tr, va, nout, classes, tag, out, device):
    t = cfg["train"]
    model = build_model(cfg, nout).to(device)
    ema = ema_wrap(model, t["ema"])
    tl, vl = make_loader(tr, cfg, True), make_loader(va, cfg, False)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    total, warm = t["epochs"] * len(tl), max(1, t["warmup_epochs"] * len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=t["amp"] and device.type == "cuda")

    if cfg["task"] == "classification":
        w = None
        if t["class_weights"]:
            cnt = np.bincount(tr["y"].values, minlength=nout).astype(np.float32)
            w = torch.tensor(cnt.sum() / (nout * np.maximum(cnt, 1)), device=device)
        crit = nn.CrossEntropyLoss(weight=w, label_smoothing=t["label_smoothing"])
    else:
        crit = nn.SmoothL1Loss()

    best, bad, hist = -1e9, 0, []
    ckpt = out / f"best_{tag}.pt"
    for ep in range(1, t["epochs"] + 1):
        model.train(); tot = 0.0; n = 0
        for x, y in tqdm(tl, desc=f"{tag} ep{ep}/{t['epochs']}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            lam, y2 = 1.0, y
            if t["mixup"] > 0 and cfg["task"] == "classification" and np.random.rand() < 0.5:
                lam = float(np.random.beta(t["mixup"], t["mixup"]))
                idx = torch.randperm(x.size(0), device=device)
                x, y2 = lam * x + (1 - lam) * x[idx], y[idx]
            with torch.autocast(device.type, enabled=t["amp"] and device.type == "cuda"):
                o = model(x).float()
                if cfg["task"] == "classification":
                    loss = lam * crit(o, y) + (1 - lam) * crit(o, y2)
                else:
                    loss = crit(o.squeeze(1), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step()
            if ema is not None:
                ema.update(model)
            tot += loss.item() * x.size(0); n += x.size(0)
        em = ema.module if ema is not None else model
        vp = predict(em, vl, cfg, device)
        sc = _score(cfg, va["y"].values, vp, classes)
        hist.append({"epoch": ep, "train_loss": tot / n, "val_score": float(sc)})
        print(f"[{tag}] ep{ep} loss={tot/n:.4f} val={sc:.4f}")
        if sc > best:
            best, bad = sc, 0
            torch.save(em.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= t["patience"]:
                print("early stop"); break
    em = ema.module if ema is not None else model
    em.load_state_dict(torch.load(ckpt, map_location=device))
    return em, hist, best


def run_cls(cfg):
    seed_everything(cfg["seed"])
    device = get_device()
    out = Path(cfg["output_dir"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    df, classes = load_df(cfg)
    reg = cfg["task"] == "regression"
    nout = 1 if reg else len(classes)
    tv, te = holdout(df, cfg)
    print(f"{cfg['name']}: {len(tv)} train/val, {len(te)} test, classes={classes}")
    test_p, oof_y, oof_p, hists, bests = [], [], [], [], []
    tl = make_loader(te, cfg, False)
    for k, (tr, va) in enumerate(make_folds(tv, cfg)):
        model, h, b = fit(cfg, tr, va, nout, classes, f"f{k}", out, device)
        test_p.append(predict(model, tl, cfg, device))
        oof_y.append(va["y"].values); oof_p.append(predict(model, make_loader(va, cfg, False), cfg, device))
        hists.append(h); bests.append(b)
        if k == 0:
            first_model = model
    tp = np.mean(test_p, 0)
    y = te["y"].values
    res = {"name": cfg["name"], "task": cfg["task"], "classes": classes, "model": cfg["model"]["name"],
           "img_size": cfg["data"]["img_size"], "folds": cfg["train"]["folds"],
           "val_best": bests, "n_train_val": len(tv), "n_test": len(te)}
    if reg:
        thr, vq = M.optimize_thresholds(np.concatenate(oof_y), np.concatenate(oof_p))
        res["test"] = M.reg_metrics(y, tp, thr); res["val_qwk_optimized"] = vq
        plots.confusion(res["test"]["confusion_matrix"], list(range(5)), out / "confusion.png", "Test")
    else:
        res["test"] = M.cls_metrics(y, tp, classes)
        plots.confusion(res["test"]["confusion_matrix"], classes, out / "confusion.png", "Test")
        plots.roc(y, tp, classes, out / "roc.png")
    plots.curves(hists[0], out / "curves.png")
    if cfg["explain"]["gradcam"]:
        try:
            from .explain import gradcam_grid
            gradcam_grid(first_model, te, cfg, classes, out / "gradcam.png", device)
        except Exception as e:  # explainability must never kill a finished run
            print("gradcam skipped:", e)
    save_json({"history": hists, **res}, out / "metrics.json")
    brief = {k: v for k, v in res["test"].items() if k not in ("report", "confusion_matrix")}
    print("TEST:", brief)
    return res
