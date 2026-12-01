from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from sklearn.model_selection import (GroupShuffleSplit, StratifiedKFold,
                                     train_test_split)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------- scanning
def scan_folder(d):
    root, exts = Path(d["root"]), set(d["exts"])
    ign_dirs = {x.lower() for x in d["ignore_dirs"]}
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        rel = p.relative_to(root).parts
        if any(x.lower() in ign_dirs for x in rel[:-1]):
            continue
        if any(s in p.name for s in d["ignore_substr"]):
            continue
        lab = p.parent.name if d["label_from"] == "parent" else p.parent.parent.name
        rows.append((str(p), lab))
    df = pd.DataFrame(rows, columns=["path", "label"])
    if df.empty:
        raise RuntimeError(f"No images found under {root}. Check data.root / label_from.")
    return df


def scan_csv(d):
    root = Path(d["root"])
    df = pd.read_csv(root / d["csv"])
    ext = d["image_ext"]
    df["path"] = [str(root / d["image_dir"] / (str(i) + ("" if str(i).endswith(ext) else ext)))
                  for i in df[d["image_col"]]]
    df["label"] = df[d["label_col"]]
    return df[["path", "label"]]


def scan_seg(d):
    root, exts, suf = Path(d["root"]), set(d["exts"]), d["mask_suffix"]
    rows, seen = [], set()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts or p.stem.endswith(suf):
            continue
        m = p.with_name(p.stem + suf + p.suffix)
        key = (p.parent.name, p.name)
        if m.exists() and key not in seen:  # dedupe nested copies
            seen.add(key)
            rows.append((str(p), str(m), p.parent.name))
    df = pd.DataFrame(rows, columns=["path", "mask", "group"])
    if df.empty:
        raise RuntimeError(f"No image/mask pairs under {root}.")
    return df


def load_df(cfg):
    d, task = cfg["data"], cfg["task"]
    if task == "segmentation":
        df = scan_seg(d)
        df["label"] = df["mask"].map(lambda m: 0)  # placeholder, stratification by group
        return df, None
    df = scan_folder(d) if d["kind"] == "folder" else scan_csv(d)
    if task == "classification":
        classes = sorted(df["label"].astype(str).unique())
        m = {c: i for i, c in enumerate(classes)}
        df["y"] = df["label"].astype(str).map(m)
        return df, classes
    df["y"] = df["label"].astype(float)  # regression (ordinal grade)
    return df, sorted(df["label"].unique().tolist())


# ----------------------------------------------------------------- splitting
def _cap(df, n, seed):
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True) if n else df


def holdout(df, cfg):
    """Fixed test split (never touched while training). Group-aware for segmentation."""
    seed, d = cfg["seed"], cfg["data"]
    df = _cap(df, cfg["train"].get("max_samples"), seed)
    if "group" in df:
        gss = GroupShuffleSplit(1, test_size=d["test_frac"], random_state=seed)
        tv, te = next(gss.split(df, groups=df["group"]))
    else:
        strat = df["y"].round().astype(int)
        tv, te = train_test_split(np.arange(len(df)), test_size=d["test_frac"],
                                  stratify=strat, random_state=seed)
    return df.iloc[tv].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def make_folds(tv, cfg):
    seed, k = cfg["seed"], cfg["train"]["folds"]
    if "group" in tv:
        if k > 1:
            from sklearn.model_selection import GroupKFold
            return [(tv.iloc[a].reset_index(drop=True), tv.iloc[b].reset_index(drop=True))
                    for a, b in GroupKFold(k).split(tv, groups=tv["group"])]
        vf = cfg["data"]["val_frac"] / (1 - cfg["data"]["test_frac"])
        a, b = next(GroupShuffleSplit(1, test_size=vf, random_state=seed).split(tv, groups=tv["group"]))
        return [(tv.iloc[a].reset_index(drop=True), tv.iloc[b].reset_index(drop=True))]
    strat = tv["y"].round().astype(int)
    if k > 1:
        sk = StratifiedKFold(k, shuffle=True, random_state=seed)
        return [(tv.iloc[a].reset_index(drop=True), tv.iloc[b].reset_index(drop=True))
                for a, b in sk.split(tv, strat)]
    vf = cfg["data"]["val_frac"] / (1 - cfg["data"]["test_frac"])
    a, b = train_test_split(np.arange(len(tv)), test_size=vf, stratify=strat, random_state=seed)
    return [(tv.iloc[a].reset_index(drop=True), tv.iloc[b].reset_index(drop=True))]


# ----------------------------------------------------------------- transforms
def build_tfms(cfg, train: bool):
    s, a = cfg["data"]["img_size"], cfg["aug"]
    norm = [A.Normalize(mean=MEAN, std=STD), ToTensorV2()]
    if not train:
        return A.Compose([A.Resize(s, s)] + norm)
    t = [A.Resize(s, s)]
    if a["hflip"]:
        t.append(A.HorizontalFlip(p=0.5))
    if a["vflip"]:
        t.append(A.VerticalFlip(p=0.5))
    if a["rotate"] or a["scale"]:
        t.append(A.Affine(scale=(1 - a["scale"], 1 + a["scale"]),
                          translate_percent=(-0.05, 0.05),
                          rotate=(-a["rotate"], a["rotate"]), p=0.7))
    if a["brightness_contrast"]:
        t.append(A.RandomBrightnessContrast(0.2, 0.2, p=0.5))
    if a["clahe"]:
        t.append(A.CLAHE(p=0.3))
    if a["color_jitter"]:
        t.append(A.ColorJitter(0.2, 0.2, 0.2, 0.03, p=0.5))
    return A.Compose(t + norm)


def _pre(img, mode):
    if mode == "ben":  # Ben Graham fundus preprocessing
        img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), 10), -4, 128)
    elif mode == "clahe":
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return img


def _load(path, limit):
    im = Image.open(path).convert("RGB")
    if max(im.size) > limit:           # shrink huge images early (fast data loading)
        im.thumbnail((limit, limit), Image.BILINEAR)
    return np.array(im)


class ImgDS(Dataset):
    def __init__(self, df, cfg, train):
        self.df, self.cfg, self.train = df.reset_index(drop=True), cfg, train
        self.tfm = build_tfms(cfg, train)
        self.task = cfg["task"]
        self.limit = cfg["data"]["img_size"] * 2
        self.pre = cfg["data"]["pre"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = _pre(_load(r["path"], self.limit), self.pre)
        if self.task == "segmentation":
            m = np.array(Image.open(r["mask"]).convert("L"))
            m = (m > 127).astype(np.uint8)
            if max(m.shape) > self.limit:
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            o = self.tfm(image=img, mask=m)
            return o["image"], o["mask"].unsqueeze(0).float()
        x = self.tfm(image=img)["image"]
        y = torch.tensor(r["y"], dtype=torch.long if self.task == "classification" else torch.float32)
        return x, y


def make_loader(df, cfg, train):
    t = cfg["train"]
    sampler = None
    if train and t["balanced_sampler"] and cfg["task"] == "classification":
        cnt = df["y"].value_counts()
        w = df["y"].map(lambda c: 1.0 / cnt[c]).values
        sampler = WeightedRandomSampler(w, len(df), replacement=True)
    return DataLoader(ImgDS(df, cfg, train), batch_size=t["batch_size"] * (1 if train else 2),
                      shuffle=train and sampler is None, sampler=sampler,
                      num_workers=cfg["data"]["num_workers"], pin_memory=torch.cuda.is_available(),
                      drop_last=train and len(df) > t["batch_size"], persistent_workers=cfg["data"]["num_workers"] > 0)
