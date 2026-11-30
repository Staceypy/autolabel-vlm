# underwater-autolabel

**Can a vision-language foundation model label underwater footage well enough to train a fast detector, when only a few human labels exist?**

Marine researchers have hours of underwater video and very little time to label it. This project tests a simple pipeline on real footage from the Limfjord in Denmark:

1. **Zero-shot pseudo-labels** with [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) (grounding prompt → JSON boxes)
2. **Measure** those labels against human ground truth, per species
3. **Fine-tune YOLO11n** (Ultralytics) on four training sets and compare
4. **Active-learning queue**: rank frames where Qwen and YOLO disagree, so a human reviews the hard cases first

## Results

> Fill in after running `notebooks/colab_experiment.ipynb`.

**Qwen3-VL zero-shot labels vs. ground truth (500 frames, IoU 0.5)**

| class | precision | recall | F1 |
|---|---|---|---|
| … | | | |

**YOLO11n on the Brackish test split**

| training set | images | labels | mAP50 | mAP50-95 |
|---|---|---|---|---|
| A_human | 100 | human | | |
| B_qwen | 500 | Qwen only | | |
| C_human_plus_qwen | 600 | 100 human + 500 Qwen | | |
| D_oracle | 600 | all human (upper bound) | | |

**What I learned:** (2–4 sentences: where Qwen fails, e.g. murky frames, fish vs. small_fish, and whether C closes the gap to D.)

## Dataset

[Brackish Underwater](https://public.roboflow.com/object-detection/brackish-underwater) by Aalborg University (CC BY 4.0): fixed camera 9 m below the Limfjord bridge, six classes (fish, small_fish, crab, shrimp, jellyfish, starfish). Pedersen et al., *Detection of Marine Animals in a New Underwater Dataset with Varying Visibility*, CVPRW 2019.

**Caveat:** frames come from continuous video and the split is frame-level, so neighbouring frames are near duplicates and fully trained detectors reach about 99% mAP50. That's why this project uses a **few-label setup**: it makes the comparison between label sources informative. The absolute numbers don't measure performance on new sites.

## How it works

```
train/images ──split──► human (100, keep GT)      ──────────────┐
                    └─► pool  (500) ──Qwen3-VL──► pseudo-labels ─┼─► build A/B/C/D ─► YOLO11n ─► test mAP
                                         │                        │
                                         └──eval vs GT──► P/R/F1   └─► review queue (Qwen vs YOLO disagreement)
```

Qwen3-VL returns `[{"bbox_2d": [x1, y1, x2, y2], "label": "crab"}]` with coordinates on a **relative 0–1000 scale**, so it converts directly to YOLO's normalised format without image sizes (`src/fishlabel/boxes.py`). The parser also handles markdown fences, output truncated by the token limit, swapped corners, out-of-frame boxes and plural or unknown labels.

## Run it

Everything heavy runs on a free **Colab T4**: open `notebooks/colab_experiment.ipynb`.

```bash
pip install -e ".[vlm,train,dev]"
fishlabel split     --data data/brackish --n-human 100 --n-pool 500
fishlabel autolabel --dtype float16          # resumable; --limit 25 to time it first
fishlabel eval      --data data/brackish
fishlabel build
fishlabel train     --epochs 50
fishlabel review    --yolo runs/pred_C/labels
```

## Tests

```bash
pip install -e ".[dev]" && pytest
```

The tests cover parsing, conversion, matching, the review queue and the whole pipeline. They run on a tiny generated dataset with a fake labeller, so no GPU or model download is needed.

## Layout

```
src/fishlabel/
  boxes.py      parse Qwen output, 0-1000 → YOLO, IoU
  autolabel.py  Qwen3-VL inference (transformers) + resumable labelling loop
  evaluate.py   one-to-one matching, per-class precision/recall/F1
  data.py       splits and the A/B/C/D training sets
  train.py      Ultralytics training + test metrics → results.csv
  review.py     disagreement-ranked review queue
  cli.py        `fishlabel` command
notebooks/colab_experiment.ipynb
tests/
```

## Next steps

- Video in, report out: ffmpeg frame sampling → detections → species counts per minute → CSV
- Small web app (Next.js + FastAPI) to upload a clip and view the report
- Try Qwen3-VL-8B, or LoRA-fine-tune Qwen3-VL-2B on the 100 human frames, and compare pseudo-label quality

![alt text](<Pasted Graphic 1.png>)