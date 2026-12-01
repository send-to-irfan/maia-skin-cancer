"""Create tiny synthetic datasets in the same layouts as the Kaggle ones, for CPU smoke tests.
    python tools/make_fake_data.py data/_fake
Then:  python -m medimg.run --config projects/03_brain_tumor_mri/config.yaml --data-root data/_fake/folder --smoke
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/_fake")
rng = np.random.default_rng(0)


def blob(label, size=96):
    im = rng.normal(100, 20, (size, size, 3)).clip(0, 255)
    yy, xx = np.mgrid[:size, :size]
    r = 8 + 6 * label
    im[((yy - size // 2) ** 2 + (xx - size // 2) ** 2) < r * r] += 80
    return Image.fromarray(im.clip(0, 255).astype(np.uint8)), (((yy - size // 2) ** 2 + (xx - size // 2) ** 2) < r * r)


for cls in ["glioma", "meningioma", "notumor"]:
    d = root / "folder" / "Training" / cls
    d.mkdir(parents=True, exist_ok=True)
    for i in range(40):
        blob(["glioma", "meningioma", "notumor"].index(cls))[0].save(d / f"{i}.jpg")

for p in range(8):  # seg: patient folders
    d = root / "seg" / f"TCGA_{p}"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        im, m = blob(1)
        im.save(d / f"TCGA_{p}_{i}.tif")
        Image.fromarray((m * 255).astype(np.uint8)).save(d / f"TCGA_{p}_{i}_mask.tif")

d = root / "csv" / "train_images"
d.mkdir(parents=True, exist_ok=True)
rows = []
for i in range(100):
    g = int(rng.integers(0, 5))
    blob(g)[0].save(d / f"id{i}.png")
    rows.append((f"id{i}", g))
pd.DataFrame(rows, columns=["id_code", "diagnosis"]).to_csv(root / "csv" / "train.csv", index=False)
print("fake data in", root)
