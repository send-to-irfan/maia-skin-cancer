"""Entry point:  python -m medimg.run --config projects/01_skin_cancer/config.yaml [--baseline] [--data-root PATH] [--set a.b=c ...]"""
import argparse

from .kaggle_dl import resolve_root
from .utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--baseline", action="store_true", help="plain ResNet recipe on the same split")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to verify the pipeline")
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. train.epochs=5")
    a = ap.parse_args()
    sets = list(a.set)
    if a.smoke:
        sets += ["train.epochs=1", "train.max_samples=80", "data.img_size=64", "train.batch_size=8",
                 "data.num_workers=0", "model.pretrained=false", "model.name=resnet18", "model.encoder=resnet18",
                 "train.amp=false", "train.ema=0", "explain.n_images=4", "train.patience=1"]
    cfg = load_config(a.config, sets, a.baseline)
    cfg["data"]["root"] = resolve_root(cfg, a.data_root)
    print("data root:", cfg["data"]["root"])
    if cfg["task"] == "segmentation":
        from .seg import run_seg
        return run_seg(cfg)
    from .train import run_cls
    return run_cls(cfg)


if __name__ == "__main__":
    main()
