"""Box utilities: parse Qwen3-VL grounding output and convert to/from YOLO format.

Qwen3-VL reports boxes as [x1, y1, x2, y2] in *relative* coordinates on a
0-1000 scale (changed from absolute pixels in Qwen2.5-VL). YOLO labels use
normalised centre/size in [0, 1], so the conversion needs no image size.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

QWEN_SCALE = 1000.0


@dataclass(frozen=True)
class Box:
    """A box in normalised xyxy coordinates (0-1)."""

    cls: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def to_yolo_line(self) -> str:
        xc = (self.x1 + self.x2) / 2
        yc = (self.y1 + self.y2) / 2
        w = self.x2 - self.x1
        h = self.y2 - self.y1
        return f"{self.cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def normalise_label(label: str) -> str:
    """'Small Fish' / 'small-fish' / 'crabs' -> 'small_fish' / 'crab'."""
    s = re.sub(r"[\s\-]+", "_", label.strip().lower())
    if s.endswith("fish"):  # 'fish' is its own plural
        return s
    if s.endswith("fishes"):
        return s[:-2]
    if s.endswith("s") and not s.endswith("ss"):
        return s[:-1]
    return s


_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_qwen_output(text: str) -> list[dict]:
    """Extract [{'bbox_2d': [...], 'label': str}, ...] from a model response.

    Handles ```json fences and recovers individual objects when the list was
    truncated by max_new_tokens.
    """
    if "```" in text:
        m = re.search(r"```(?:json)?\s*(.*?)(?:```|$)", text, re.DOTALL)
        if m:
            text = m.group(1)
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            data = [data]
    except json.JSONDecodeError:
        data = []
        for chunk in _OBJ_RE.findall(text):
            try:
                data.append(json.loads(chunk))
            except json.JSONDecodeError:
                continue
    out = []
    for item in data:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox_2d") or item.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            continue
        try:
            bbox = [float(v) for v in bbox]
        except (TypeError, ValueError):
            continue
        out.append({"bbox_2d": bbox, "label": str(item.get("label", ""))})
    return out


def qwen_to_boxes(
    items: list[dict], class_to_id: dict[str, int]
) -> tuple[list[Box], list[str]]:
    """Convert parsed Qwen items to Boxes. Returns (boxes, unknown_labels)."""
    boxes, unknown = [], []
    for item in items:
        name = normalise_label(item["label"])
        if name not in class_to_id:
            unknown.append(item["label"])
            continue
        x1, y1, x2, y2 = (min(max(v / QWEN_SCALE, 0.0), 1.0) for v in item["bbox_2d"])
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        b = Box(class_to_id[name], x1, y1, x2, y2)
        if b.area > 0:
            boxes.append(b)
    return boxes, unknown


def read_yolo_labels(path: Path) -> list[Box]:
    """Read a YOLO txt file (cls xc yc w h [conf])."""
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        xc, yc, w, h = map(float, parts[1:5])
        conf = float(parts[5]) if len(parts) > 5 else 1.0
        boxes.append(Box(cls, xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2, conf))
    return boxes


def write_yolo_labels(path: Path, boxes: list[Box]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(b.to_yolo_line() + "\n" for b in boxes))


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0
