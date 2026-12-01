"""Refresh the results table + figures in README.md from results/<name>/metrics.json.
    python tools/update_readme.py
"""
import json, re
from pathlib import Path
import yaml

R = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(R / "config.yaml"))
n = cfg["name"]


def load(name):
    p = R / "results" / name / "metrics.json"
    return json.load(open(p)) if p.exists() else None


def fmt(m):
    if not m:
        return "_not run yet_"
    keys = ["auc", "accuracy", "macro_f1", "balanced_accuracy", "sensitivity", "specificity", "qwk", "dice", "iou"]
    return ", ".join(f"{k}={m['test'][k]:.4f}" for k in keys if m["test"].get(k) is not None)


full, base = load(n), load(n + "_baseline")
lines = ["| run | model | test metrics |", "|---|---|---|",
         f"| baseline | {base['model'] if base else 'resnet50'} | {fmt(base)} |",
         f"| **ours** | {full['model'] if full else '-'} | {fmt(full)} |", ""]
for f in ["confusion.png", "roc.png", "curves.png", "gradcam.png", "predictions.png"]:
    if (R / "results" / n / f).exists():
        lines.append(f"![{f}](results/{n}/{f})")
block = "<!-- RESULTS -->\n" + "\n".join(lines) + "\n<!-- /RESULTS -->"
t = (R / "README.md").read_text(encoding="utf-8")
t = re.sub(r"<!-- RESULTS -->.*?<!-- /RESULTS -->", lambda _: block, t, flags=re.S)
(R / "README.md").write_text(t, encoding="utf-8")
print("README updated")
