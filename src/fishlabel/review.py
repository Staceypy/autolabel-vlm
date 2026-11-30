"""Active-learning review queue: which frames should a human look at first?

Qwen3-VL gives no confidence scores, so we use *disagreement* between two
independent labellers (Qwen pseudo-labels vs. a trained YOLO model's
predictions). Frames where they disagree most are the most likely to hold
label errors or hard cases, so they go to the top of the queue.
"""

from __future__ import annotations

from pathlib import Path

from .boxes import read_yolo_labels
from .evaluate import match


def disagreement(a_file: Path, b_file: Path, thr: float = 0.5) -> float:
    """0 = identical boxes, 1 = nothing in common. 1 - (2*matched / (n_a + n_b))."""
    a, b = read_yolo_labels(a_file), read_yolo_labels(b_file)
    if not a and not b:
        return 0.0
    m, _, _ = match(a, b, thr)
    return round(1 - 2 * len(m) / (len(a) + len(b)), 4)


def review_queue(qwen_dir: Path, yolo_dir: Path, top: int = 50, thr: float = 0.5) -> list[tuple[str, float]]:
    scores = [(f.stem, disagreement(f, yolo_dir / f.name, thr)) for f in sorted(qwen_dir.glob("*.txt"))]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top]
