"""Compare predicted labels (e.g. Qwen pseudo-labels) against ground truth.

Greedy one-to-one matching per image and class at an IoU threshold, then
per-class precision / recall / F1. Simple and transparent on purpose: use
Ultralytics' own val() for mAP of trained YOLO models.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .boxes import Box, iou, read_yolo_labels


def match(preds: list[Box], gts: list[Box], thr: float = 0.5) -> tuple[list[tuple[Box, Box, float]], list[Box], list[Box]]:
    """Return (matches, unmatched_preds, unmatched_gts). Same-class matches only."""
    pairs = sorted(
        ((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts) if p.cls == g.cls),
        reverse=True,
    )
    used_p, used_g, matches = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((preds[i], gts[j], v))
    fp = [p for i, p in enumerate(preds) if i not in used_p]
    fn = [g for j, g in enumerate(gts) if j not in used_g]
    return matches, fp, fn


def evaluate_dirs(pred_dir: Path, gt_dir: Path, names: list[str], thr: float = 0.5) -> dict:
    """Evaluate every label file in pred_dir against the same-named file in gt_dir."""
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    n_images = 0
    for pred_file in sorted(pred_dir.glob("*.txt")):
        n_images += 1
        m, f_p, f_n = match(read_yolo_labels(pred_file), read_yolo_labels(gt_dir / pred_file.name), thr)
        for p, _, _ in m:
            tp[p.cls] += 1
        for p in f_p:
            fp[p.cls] += 1
        for g in f_n:
            fn[g.cls] += 1

    def prf(t: int, f_p: int, f_n: int) -> dict:
        p = t / (t + f_p) if t + f_p else 0.0
        r = t / (t + f_n) if t + f_n else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {"tp": t, "fp": f_p, "fn": f_n, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    per_class = {name: prf(tp[i], fp[i], fn[i]) for i, name in enumerate(names)}
    overall = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    return {"images": n_images, "iou_threshold": thr, "overall": overall, "per_class": per_class}


def format_table(result: dict) -> str:
    rows = ["| class | precision | recall | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|"]
    items = list(result["per_class"].items()) + [("**overall**", result["overall"])]
    for name, r in items:
        rows.append(f"| {name} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['tp']} | {r['fp']} | {r['fn']} |")
    return "\n".join(rows)
