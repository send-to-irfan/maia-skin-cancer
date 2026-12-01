"""Check a dataset BEFORE training: prints how many images were found per label, and example paths.

    python tools/inspect_data.py --config config.yaml [--data-root PATH]

If the classes or counts look wrong, fix data.label_from / data.ignore_dirs / data.ignore_substr in config.yaml.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from medimg.data import load_df  # noqa: E402
from medimg.kaggle_dl import resolve_root  # noqa: E402
from medimg.utils import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--data-root", default=None)
a = ap.parse_args()
cfg = load_config(a.config)
cfg["data"]["root"] = resolve_root(cfg, a.data_root)
df, classes = load_df(cfg)
print("root   :", cfg["data"]["root"])
print("images :", len(df))
if cfg["task"] == "segmentation":
    print("patients:", df["group"].nunique())
else:
    print(df["label"].value_counts().to_string())
print("example:", df["path"].iloc[0])
