"""End-to-end test on a tiny fake dataset with a fake labeller (no GPU, no downloads)."""

from pathlib import Path

import yaml
from PIL import Image

from fishlabel import data
from fishlabel.autolabel import autolabel, build_prompt
from fishlabel.boxes import Box, write_yolo_labels
from fishlabel.evaluate import evaluate_dirs, match
from fishlabel.review import disagreement, review_queue

NAMES = ["crab", "fish", "jellyfish", "shrimp", "small_fish", "starfish"]


def make_dataset(root: Path, n_train: int = 10) -> Path:
    (root).mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": NAMES}))
    for split, n in [("train", n_train), ("valid", 2), ("test", 2)]:
        (root / split / "images").mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (64, 36), (0, 60, 90)).save(root / split / "images" / f"{split}_{i}.jpg")
            # every image: one crab in the lower-left quarter
            write_yolo_labels(root / split / "labels" / f"{split}_{i}.txt", [Box(0, 0.0, 0.5, 0.5, 1.0)])
    return root


def fake_labeler(image_path: Path, prompt: str) -> str:
    """Finds the crab correctly on even frames, calls it a fish on odd frames, and invents a seal."""
    i = int(image_path.stem.split("_")[-1])
    label = "crab" if i % 2 == 0 else "fish"
    return f'```json\n[{{"bbox_2d": [0, 500, 500, 1000], "label": "{label}"}}, {{"bbox_2d": [600, 600, 700, 700], "label": "seal"}}]\n```'


def test_prompt_uses_plain_names():
    p = build_prompt(NAMES)
    assert '"crab, fish, jellyfish, shrimp, small fish, starfish"' in p
    assert "JSON" in p


def test_full_pipeline(tmp_path: Path):
    root = make_dataset(tmp_path / "brackish")
    assert data.load_names(root) == NAMES

    split = data.pick_split(root, n_human=3, n_pool=6, seed=1)
    assert not set(split["human"]) & set(split["pool"])
    assert split == data.pick_split(root, n_human=3, n_pool=6, seed=1)  # deterministic

    qwen_dir = tmp_path / "runs" / "qwen_labels"
    images = [root / "train" / "images" / n for n in split["pool"]]
    stats = autolabel(images, NAMES, qwen_dir, fake_labeler)
    assert stats["images"] == 6 and stats["unknown_labels"] == {"seal": 6}
    # resume skips work already done
    assert autolabel(images, NAMES, qwen_dir, fake_labeler)["skipped"] == 6

    result = evaluate_dirs(qwen_dir, root / "train" / "labels", NAMES)
    even = sum(1 for n in split["pool"] if int(Path(n).stem.split("_")[-1]) % 2 == 0)
    assert result["images"] == 6
    assert result["per_class"]["crab"]["tp"] == even
    assert result["per_class"]["crab"]["fn"] == 6 - even
    assert result["per_class"]["fish"]["fp"] == 6 - even

    yamls = data.build_variants(split, qwen_dir, tmp_path / "runs" / "datasets")
    assert set(yamls) == {"A_human", "B_qwen", "C_human_plus_qwen", "D_oracle"}
    counts = {k: len(list((tmp_path / "runs" / "datasets" / k / "images").iterdir())) for k in yamls}
    assert counts == {"A_human": 3, "B_qwen": 6, "C_human_plus_qwen": 9, "D_oracle": 9}
    cfg = yaml.safe_load(yamls["C_human_plus_qwen"].read_text())
    assert cfg["names"][0] == "crab" and cfg["val"].endswith("valid/images")
    # B uses Qwen labels, D uses ground truth for the same pool images
    pool0 = Path(split["pool"][0]).stem + ".txt"
    b = (tmp_path / "runs/datasets/B_qwen/labels" / pool0).read_text()
    assert b == (qwen_dir / pool0).read_text()
    d = (tmp_path / "runs/datasets/D_oracle/labels" / pool0).read_text()
    assert d == (root / "train/labels" / pool0).read_text()


def test_match_is_one_to_one():
    g = [Box(0, 0, 0, 0.5, 0.5)]
    p = [Box(0, 0, 0, 0.5, 0.5), Box(0, 0.01, 0, 0.5, 0.5)]
    m, fp, fn = match(p, g)
    assert len(m) == 1 and len(fp) == 1 and fn == []


def test_review_queue_ranks_disagreement(tmp_path: Path):
    q, y = tmp_path / "q", tmp_path / "y"
    same = [Box(0, 0, 0, 0.5, 0.5)]
    write_yolo_labels(q / "agree.txt", same)
    write_yolo_labels(y / "agree.txt", same)
    write_yolo_labels(q / "disagree.txt", same)
    write_yolo_labels(y / "disagree.txt", [Box(1, 0.6, 0.6, 0.9, 0.9)])
    assert disagreement(q / "agree.txt", y / "agree.txt") == 0.0
    assert disagreement(q / "disagree.txt", y / "disagree.txt") == 1.0
    assert review_queue(q, y)[0][0] == "disagree"
