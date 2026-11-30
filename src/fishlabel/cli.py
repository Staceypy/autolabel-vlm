"""Command line: `fishlabel <command> ...`  (run `fishlabel -h`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import data


def cmd_split(a):
    split = data.pick_split(Path(a.data), a.n_human, a.n_pool, a.seed)
    data.save_split(split, Path(a.out))
    print(f"human={len(split['human'])} pool={len(split['pool'])} -> {a.out}")


def cmd_autolabel(a):
    from .autolabel import QwenLabeler, autolabel

    split = data.load_split(Path(a.split))
    root = Path(split["data_root"])
    names = data.load_names(root)
    images = [root / "train" / "images" / n for n in split[a.subset]]
    if a.limit:
        images = images[: a.limit]
    labeler = QwenLabeler(a.model, dtype=a.dtype, max_side=a.max_side)
    stats = autolabel(images, names, Path(a.out), labeler)
    print(json.dumps(stats, indent=2))


def cmd_eval(a):
    from .evaluate import evaluate_dirs, format_table

    names = data.load_names(Path(a.data))
    result = evaluate_dirs(Path(a.pred), Path(a.data) / "train" / "labels", names, a.iou)
    print(format_table(result))
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=2))


def cmd_build(a):
    split = data.load_split(Path(a.split))
    yamls = data.build_variants(split, Path(a.qwen), Path(a.out))
    for k, v in yamls.items():
        print(f"{k}: {v}")


def cmd_train(a):
    from .train import results_markdown, train_variants

    out = Path(a.datasets)
    yamls = {p.stem: p for p in sorted(out.glob("*.yaml"))}
    if a.only:
        yamls = {k: v for k, v in yamls.items() if k in a.only}
    rows = train_variants(yamls, Path(a.out), a.model, a.epochs, a.imgsz, a.batch, a.seed)
    print(results_markdown(rows))


def cmd_review(a):
    from .review import review_queue

    for stem, score in review_queue(Path(a.qwen), Path(a.yolo), a.top):
        print(f"{score:.3f}  {stem}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="fishlabel", description="Qwen3-VL auto-labelling + YOLO fine-tuning for underwater footage")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("split", help="pick human-labelled and pool images from train/")
    s.add_argument("--data", required=True, help="YOLO dataset root containing data.yaml")
    s.add_argument("--n-human", type=int, default=100)
    s.add_argument("--n-pool", type=int, default=500)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="runs/split.json")
    s.set_defaults(func=cmd_split)

    s = sub.add_parser("autolabel", help="label images with Qwen3-VL (needs a GPU)")
    s.add_argument("--split", default="runs/split.json")
    s.add_argument("--subset", choices=["pool", "human"], default="pool")
    s.add_argument("--out", default="runs/qwen_labels")
    s.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    s.add_argument("--dtype", choices=["auto", "float16", "bfloat16"], default="auto", help="use float16 on a Colab T4")
    s.add_argument("--max-side", type=int, default=1024)
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(func=cmd_autolabel)

    s = sub.add_parser("eval", help="precision/recall of pseudo-labels vs ground truth")
    s.add_argument("--data", required=True)
    s.add_argument("--pred", default="runs/qwen_labels")
    s.add_argument("--iou", type=float, default=0.5)
    s.add_argument("--out", default="runs/qwen_eval.json")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("build", help="build the A/B/C/D training sets")
    s.add_argument("--split", default="runs/split.json")
    s.add_argument("--qwen", default="runs/qwen_labels")
    s.add_argument("--out", default="runs/datasets")
    s.set_defaults(func=cmd_build)

    s = sub.add_parser("train", help="fine-tune YOLO on each training set and test it")
    s.add_argument("--datasets", default="runs/datasets")
    s.add_argument("--out", default="runs/train")
    s.add_argument("--model", default="yolo11n.pt")
    s.add_argument("--epochs", type=int, default=50)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--only", nargs="*", help="e.g. --only A_human C_human_plus_qwen")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("review", help="rank frames where Qwen and YOLO disagree most")
    s.add_argument("--qwen", default="runs/qwen_labels")
    s.add_argument("--yolo", required=True, help="dir of YOLO predictions saved with save_txt=True")
    s.add_argument("--top", type=int, default=50)
    s.set_defaults(func=cmd_review)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
