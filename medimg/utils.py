import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse(v: str):
    return yaml.safe_load(v)


def load_config(path, sets=None, baseline=False):
    base = yaml.safe_load(open(REPO / "configs" / "base.yaml"))
    cfg = deep_merge(base, yaml.safe_load(open(path)))
    if baseline:
        bl = yaml.safe_load(open(REPO / "configs" / "baseline.yaml"))
        suffix = bl.pop("name_suffix", "_baseline")
        cfg = deep_merge(cfg, bl)
        cfg["name"] = cfg["name"] + suffix
    for s in sets or []:
        key, val = s.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse(val)
    return cfg


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)
