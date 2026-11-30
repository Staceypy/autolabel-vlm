"""Auto-label images with Qwen3-VL (zero-shot grounding) and write YOLO label files.

Heavy imports (torch, transformers) happen inside `QwenLabeler` so the rest of
the package and the tests run without a GPU.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .boxes import parse_qwen_output, qwen_to_boxes, write_yolo_labels

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"

# Plain-English names help the model; keys must match data.yaml names.
PROMPT_NAMES = {
    "fish": "fish",
    "small_fish": "small fish",
    "crab": "crab",
    "shrimp": "shrimp",
    "jellyfish": "jellyfish",
    "starfish": "starfish",
}


def build_prompt(class_names: list[str]) -> str:
    cats = ", ".join(PROMPT_NAMES.get(n, n.replace("_", " ")) for n in class_names)
    return (
        "This is a frame from an underwater camera. "
        f'Locate every instance that belongs to the following categories: "{cats}". '
        "Report bbox coordinates in JSON format."
    )


class QwenLabeler:
    def __init__(self, model_id: str = DEFAULT_MODEL, dtype: str = "auto", max_side: int = 1024):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError(
                "No GPU found. Qwen3-VL on CPU takes many minutes per image. "
                "In Colab: Runtime -> Change runtime type -> T4 GPU, then rerun the notebook from the top."
            )
        torch_dtype = {"auto": "auto", "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch_dtype, device_map="auto")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.max_side = max_side
        self._torch = torch
        print(f"Loaded {model_id} on {self.model.device} ({self.model.dtype})", flush=True)

    def __call__(self, image_path: Path, prompt: str, max_new_tokens: int = 1024) -> str:
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        img.thumbnail((self.max_side, self.max_side))  # coords are relative, so resizing is safe
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        with self._torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = out[0][inputs.input_ids.shape[1] :]
        return self.processor.decode(trimmed, skip_special_tokens=True)


def autolabel(
    images: list[Path],
    class_names: list[str],
    out_dir: Path,
    labeler,
    resume: bool = True,
) -> dict:
    """Label `images`, writing out_dir/<stem>.txt plus out_dir/raw.jsonl (model text, for debugging).

    `labeler` is any callable (image_path, prompt) -> str, so it can be faked in tests.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    class_to_id = {n: i for i, n in enumerate(class_names)}
    prompt = build_prompt(class_names)
    stats = {"images": 0, "skipped": 0, "boxes": 0, "unknown_labels": {}, "seconds": 0.0}
    t0 = time.time()
    with open(out_dir / "raw.jsonl", "a") as raw:
        for i, img in enumerate(images, 1):
            label_file = out_dir / f"{img.stem}.txt"
            if resume and label_file.exists():
                stats["skipped"] += 1
                continue
            t_img = time.time()
            text = labeler(img, prompt)
            boxes, unknown = qwen_to_boxes(parse_qwen_output(text), class_to_id)
            write_yolo_labels(label_file, boxes)
            raw.write(json.dumps({"image": img.name, "response": text}) + "\n")
            stats["images"] += 1
            stats["boxes"] += len(boxes)
            for u in unknown:
                stats["unknown_labels"][u] = stats["unknown_labels"].get(u, 0) + 1
            print(f"{i}/{len(images)} {img.name}: {len(boxes)} boxes, {time.time() - t_img:.1f}s", flush=True)
    stats["seconds"] = round(time.time() - t0, 1)
    return stats
