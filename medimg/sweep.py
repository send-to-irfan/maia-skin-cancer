"""Hyper-parameter search that selects ONLY on validation scores (never on the test split).

    python -m medimg.sweep --config config.yaml --trials 6 --epochs 8

Random search over backbone / lr / resolution / regularisation. Each trial is a short run. Writes
outputs/sweep_<name>/best.yaml and prints the --set string to use for the final full-length run.
Run it on a Colab/Kaggle GPU (about 6 trials x 5-10 min).
"""
import argparse
import random
import time
from pathlib import Path

import yaml

from .kaggle_dl import resolve_root
from .utils import load_config

CLS_SPACE = {
    "model.name": ["convnext_small.fb_in22k_ft_in1k", "convnext_tiny.fb_in22k_ft_in1k",
                   "tf_efficientnetv2_s.in21k_ft_in1k", "efficientnet_b3.ra2_in1k", "resnet50.a1_in1k"],
    "train.lr": [5e-5, 1e-4, 2e-4, 4e-4],
    "train.weight_decay": [0.01, 0.05, 0.1],
    "train.label_smoothing": [0.0, 0.1],
    "train.mixup": [0.0, 0.2],
    "model.drop_path_rate": [0.0, 0.1, 0.2],
}
SEG_SPACE = {
    "model.arch": ["Unet", "UnetPlusPlus", "FPN"],
    "model.encoder": ["efficientnet-b4", "resnet50", "resnext50_32x4d"],
    "train.lr": [1e-4, 3e-4, 6e-4],
    "train.weight_decay": [0.0, 0.01, 0.05],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    base = load_config(a.config)
    root = resolve_root(base, a.data_root)
    space = SEG_SPACE if base["task"] == "segmentation" else CLS_SPACE
    rng = random.Random(a.seed)
    out = Path(base["output_dir"]) / f"sweep_{base['name']}"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for t in range(a.trials):
        pick = {k: rng.choice(v) for k, v in space.items()}
        sets = [f"{k}={v}" for k, v in pick.items()] + [
            f"train.epochs={a.epochs}", "train.folds=1", "explain.gradcam=false", f"name={base['name']}_trial{t}",
            f"output_dir={out}"]
        cfg = load_config(a.config, sets)
        cfg["data"]["root"] = root
        t0 = time.time()
        try:
            if cfg["task"] == "segmentation":
                from .seg import run_seg as run
            else:
                from .train import run_cls as run
            res = run(cfg)
            score = max(res["val_best"])           # VALIDATION score, not test
        except Exception as e:                      # e.g. out-of-memory for a big backbone: skip trial
            print("trial failed:", e)
            score = float("-inf")
        results.append({"trial": t, "params": pick, "val_score": score, "minutes": (time.time() - t0) / 60})
        print(f"trial {t}: val={score:.4f} {pick}")
    results.sort(key=lambda r: r["val_score"], reverse=True)
    best = results[0]
    yaml.safe_dump({"best": best, "all": results}, open(out / "best.yaml", "w"), sort_keys=False)
    print("\nBEST (by validation):", best["val_score"])
    print("Use for the final run:\n  --set " + " ".join(f"{k}={v}" for k, v in best["params"].items()))


if __name__ == "__main__":
    main()
