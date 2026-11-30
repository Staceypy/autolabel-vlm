"""Train one YOLO model per dataset variant and collect test-set metrics."""

from __future__ import annotations

import csv
from pathlib import Path


def train_variants(
    yamls: dict[str, Path],
    out_dir: Path,
    model: str = "yolo11n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    seed: int = 0,
) -> list[dict]:
    from ultralytics import YOLO

    # Ultralytics nests a relative `project` under runs/detect/, so pass an absolute path.
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, data_yaml in yamls.items():
        print(f"=== training {variant} ===")
        yolo = YOLO(model)
        yolo.train(
            data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, seed=seed,
            project=str(out_dir), name=variant, exist_ok=True, plots=True,
        )
        metrics = yolo.val(data=str(data_yaml), split="test", project=str(out_dir), name=f"{variant}_test", exist_ok=True)
        n_train = len(list((Path(data_yaml).parent / variant / "images").iterdir()))
        rows.append({
            "variant": variant,
            "train_images": n_train,
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
        })
        write_results(rows, out_dir / "results.csv")  # save after each run in case Colab disconnects
    return rows


def write_results(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def results_markdown(rows: list[dict]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)
