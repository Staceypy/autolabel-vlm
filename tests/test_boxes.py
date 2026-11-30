from pathlib import Path

import pytest

from fishlabel.boxes import Box, iou, normalise_label, parse_qwen_output, qwen_to_boxes, read_yolo_labels, write_yolo_labels

CLASSES = {"fish": 0, "small_fish": 1, "crab": 2, "starfish": 3, "jellyfish": 4, "shrimp": 5}


def test_parse_fenced_json():
    text = '```json\n[{"bbox_2d": [100, 200, 300, 400], "label": "crab"}]\n```'
    assert parse_qwen_output(text) == [{"bbox_2d": [100.0, 200.0, 300.0, 400.0], "label": "crab"}]


def test_parse_truncated_list_recovers_complete_objects():
    text = '[{"bbox_2d": [1, 2, 3, 4], "label": "fish"}, {"bbox_2d": [5, 6, 7, 8], "label": "crab"}, {"bbox_2d": [9, 10'
    items = parse_qwen_output(text)
    assert [i["label"] for i in items] == ["fish", "crab"]


def test_parse_ignores_garbage():
    assert parse_qwen_output("I could not find any animals.") == []
    assert parse_qwen_output('[{"bbox_2d": [1, 2], "label": "fish"}]') == []


@pytest.mark.parametrize("raw,expected", [
    ("Small Fish", "small_fish"), ("small-fish", "small_fish"), ("crabs", "crab"),
    ("fish", "fish"), ("fishes", "fish"), ("Starfishes", "starfish"), ("jellyfish", "jellyfish"), ("shrimps", "shrimp"),
])
def test_normalise_label(raw, expected):
    assert normalise_label(raw) == expected


def test_qwen_to_boxes_scales_clamps_and_reports_unknown():
    items = [
        {"bbox_2d": [0, 0, 500, 1000], "label": "crab"},
        {"bbox_2d": [900, 900, 1200, 1100], "label": "fish"},  # partly outside frame -> clamped
        {"bbox_2d": [10, 10, 20, 20], "label": "seal"},
        {"bbox_2d": [50, 50, 50, 80], "label": "fish"},  # zero width -> dropped
    ]
    boxes, unknown = qwen_to_boxes(items, CLASSES)
    assert unknown == ["seal"]
    assert boxes[0] == Box(2, 0.0, 0.0, 0.5, 1.0)
    assert boxes[1] == Box(0, 0.9, 0.9, 1.0, 1.0)
    assert len(boxes) == 2
    assert boxes[0].to_yolo_line() == "2 0.250000 0.500000 0.500000 1.000000"


def test_swapped_corners_are_fixed():
    boxes, _ = qwen_to_boxes([{"bbox_2d": [500, 600, 100, 200], "label": "fish"}], CLASSES)
    assert boxes[0] == Box(0, 0.1, 0.2, 0.5, 0.6)


def test_yolo_roundtrip(tmp_path: Path):
    b = [Box(1, 0.1, 0.2, 0.3, 0.6)]
    write_yolo_labels(tmp_path / "a.txt", b)
    back = read_yolo_labels(tmp_path / "a.txt")
    assert back[0].cls == 1
    assert back[0].x1 == pytest.approx(0.1) and back[0].y2 == pytest.approx(0.6)
    assert read_yolo_labels(tmp_path / "missing.txt") == []


def test_iou():
    a = Box(0, 0, 0, 0.5, 0.5)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Box(0, 0.5, 0.5, 1, 1)) == 0.0
    assert iou(a, Box(0, 0.25, 0, 0.75, 0.5)) == pytest.approx(1 / 3)
