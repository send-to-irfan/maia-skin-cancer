import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score)


def cls_metrics(y, probs, classes):
    pred = probs.argmax(1)
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "kappa": cohen_kappa_score(y, pred),
        "n": int(len(y)),
    }
    try:
        if len(classes) == 2:
            out["auc"] = roc_auc_score(y, probs[:, 1])
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            out["sensitivity"] = tp / max(tp + fn, 1)
            out["specificity"] = tn / max(tn + fp, 1)
        else:
            out["auc"] = roc_auc_score(y, probs, multi_class="ovr", average="macro",
                                       labels=list(range(len(classes))))
    except ValueError:
        out["auc"] = None
    out["confusion_matrix"] = confusion_matrix(y, pred, labels=list(range(len(classes)))).tolist()
    out["report"] = classification_report(y, pred, target_names=[str(c) for c in classes],
                                          output_dict=True, zero_division=0)
    return out


def to_grade(x, thr=(0.5, 1.5, 2.5, 3.5)):
    return np.digitize(x, thr)


def qwk(y, pred_cont, thr=(0.5, 1.5, 2.5, 3.5)):
    return cohen_kappa_score(y.astype(int), to_grade(pred_cont, thr), weights="quadratic")


def optimize_thresholds(y, pred, n_iter=3):
    thr = [0.5, 1.5, 2.5, 3.5]
    best = qwk(y, pred, thr)
    for _ in range(n_iter):
        for i in range(len(thr)):
            for c in np.linspace(thr[i] - 0.4, thr[i] + 0.4, 17):
                t = thr.copy(); t[i] = c
                if t != sorted(t):
                    continue
                s = qwk(y, pred, t)
                if s > best:
                    best, thr = s, t
    return thr, best


def reg_metrics(y, pred, thr):
    from sklearn.metrics import mean_absolute_error
    g = to_grade(pred, thr)
    return {"qwk": qwk(y, pred, thr), "accuracy": accuracy_score(y.astype(int), g),
            "mae": mean_absolute_error(y, pred), "thresholds": list(thr), "n": int(len(y)),
            "confusion_matrix": confusion_matrix(y.astype(int), g, labels=list(range(5))).tolist()}


def seg_scores(prob, mask, thr=0.5, eps=1e-6):
    p = (prob > thr).astype(np.float32)
    inter = (p * mask).sum((1, 2, 3))
    dice = (2 * inter + eps) / (p.sum((1, 2, 3)) + mask.sum((1, 2, 3)) + eps)
    iou = (inter + eps) / (p.sum((1, 2, 3)) + mask.sum((1, 2, 3)) - inter + eps)
    return dice, iou
