"""Dataset helpers for a YOLO-format export (e.g. Roboflow 'Brackish Underwater').

Expected layout (Roboflow "YOLOv8" export):

    brackish/
      data.yaml            # contains `names`
      train/images  train/labels
      valid/images  valid/labels
      test/images   test/labels
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_names(data_root: Path) -> list[str]:
    cfg = yaml.safe_load((data_root / "data.yaml").read_text())
    names = cfg["names"]
    if isinstance(names, dict):  # {0: 'fish', ...}
        names = [names[k] for k in sorted(names)]
    return list(names)


def list_images(images_dir: Path) -> list[Path]:
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def pick_split(data_root: Path, n_human: int, n_pool: int, seed: int = 0) -> dict:
    """Choose disjoint train images: `human` (keep GT labels) and `pool` (to be auto-labelled).

    Note: Brackish frames come from video, so neighbouring frames are near
    duplicates. Random sampling is fine for this comparison, but don't read
    absolute scores as real-world accuracy.
    """
    images = [p.name for p in list_images(data_root / "train" / "images")]
    if n_human + n_pool > len(images):
        raise ValueError(f"Asked for {n_human + n_pool} images but train has {len(images)}")
    rng = random.Random(seed)
    rng.shuffle(images)
    return {
        "data_root": str(data_root.resolve()),
        "seed": seed,
        "human": sorted(images[:n_human]),
        "pool": sorted(images[n_human : n_human + n_pool]),
    }


def save_split(split: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2))


def load_split(path: Path) -> dict:
    return json.loads(path.read_text())


def _label_name(image_name: str) -> str:
    return Path(image_name).stem + ".txt"


def build_variants(split: dict, qwen_labels: Path, out_dir: Path) -> dict[str, Path]:
    """Create the four training sets and their Ultralytics data YAMLs.

    A  human        : n_human images, ground-truth labels   (few-label baseline)
    B  qwen         : pool images, Qwen labels only          (zero human labels)
    C  human+qwen   : A + B                                   (the interesting one)
    D  oracle       : human + pool, all ground-truth labels   (upper bound)

    Validation and test always use the original human-labelled splits.
    """
    root = Path(split["data_root"])
    names = load_names(root)
    gt_labels = root / "train" / "labels"
    src_images = root / "train" / "images"

    plans = {
        "A_human": [(n, gt_labels) for n in split["human"]],
        "B_qwen": [(n, qwen_labels) for n in split["pool"]],
        "C_human_plus_qwen": [(n, gt_labels) for n in split["human"]] + [(n, qwen_labels) for n in split["pool"]],
        "D_oracle": [(n, gt_labels) for n in split["human"] + split["pool"]],
    }
    yamls = {}
    for variant, items in plans.items():
        img_dir = out_dir / variant / "images"
        lbl_dir = out_dir / variant / "labels"
        if (out_dir / variant).exists():
            shutil.rmtree(out_dir / variant)
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        missing = 0
        for name, label_src in items:
            shutil.copy2(src_images / name, img_dir / name)  # copy, not symlink: Ultralytics maps images/ -> labels/ by path
            src = label_src / _label_name(name)
            if src.exists():
                shutil.copy2(src, lbl_dir / src.name)
            else:
                if label_src == qwen_labels:
                    missing += 1
                (lbl_dir / _label_name(name)).write_text("")  # background image
        if missing:
            print(f"[{variant}] warning: {missing} images had no Qwen label file (run autolabel on the pool first)")
        cfg = {
            "path": str((out_dir / variant).resolve()),
            "train": "images",
            "val": str((root / "valid" / "images").resolve()),
            "test": str((root / "test" / "images").resolve()),
            "names": {i: n for i, n in enumerate(names)},
        }
        y = out_dir / f"{variant}.yaml"
        y.write_text(yaml.safe_dump(cfg, sort_keys=False))
        yamls[variant] = y
    return yamls
