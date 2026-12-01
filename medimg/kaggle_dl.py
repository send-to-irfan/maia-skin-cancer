"""Locate (or download) a project's Kaggle dataset.

Order: explicit --data-root  >  /kaggle/input/<slug>  >  data/<name> (download via kaggle CLI).
On Colab: upload kaggle.json once (see notebooks/colab_runner.ipynb).
For competitions (e.g. APTOS) you must first click "Join/Accept rules" on kaggle.com.
"""
import os
import subprocess
import zipfile
from pathlib import Path

from .utils import REPO


def resolve_root(cfg, cli_root=None):
    if cli_root:
        return str(cli_root)
    if cfg["data"].get("root"):
        return cfg["data"]["root"]
    k = cfg.get("kaggle", {})
    slug = k.get("slug", "").split("/")[-1]
    kin = Path("/kaggle/input")
    if kin.exists() and slug:
        for cand in [kin / slug, *kin.glob(f"*{slug}*"), *kin.glob(f"*/{slug}"), *kin.glob(f"*/*/{slug}")]:
            if cand.exists():
                return str(cand)
    dest = REPO / "data" / cfg["name"].replace("_baseline", "")
    if dest.exists() and any(dest.iterdir()):
        return str(dest)
    return download(k, dest)


def download(k, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    if k.get("type", "dataset") == "competition":
        cmd = ["kaggle", "competitions", "download", "-c", k["slug"], "-p", str(dest)]
    else:
        cmd = ["kaggle", "datasets", "download", "-d", k["slug"], "-p", str(dest)]
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)
    for z in dest.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
        z.unlink()
    return str(dest)
