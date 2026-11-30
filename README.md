# underwater-autolabel

**Can a vision-language foundation model label underwater footage well enough to train a fast detector, when only a few human labels exist?**

Marine researchers have hours of underwater video and very little time to label it. This project tests a simple pipeline on real footage from the Limfjord in Denmark:

1. **Zero-shot pseudo-labels** with [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) (grounding prompt → JSON boxes)
2. **Measure** those labels against human ground truth, per species
3. **Fine-tune YOLO11n** (Ultralytics) on four training sets and compare

## Results

**Qwen3-VL-4B zero-shot labels vs. ground truth (500 pool frames, IoU 0.5)**

| class | GT objects | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| crab | 405 | 0 | 10 | 405 | 0.00 | 0.00 | 0.00 |
| small_fish | 400 | 88 | 88 | 312 | 0.50 | 0.22 | 0.31 |
| starfish | 285 | 35 | 4 | 250 | 0.90 | 0.12 | 0.22 |
| fish | 116 | 39 | 67 | 77 | 0.37 | 0.34 | 0.35 |
| shrimp | 27 | 0 | 1 | 27 | 0.00 | 0.00 | 0.00 |
| jellyfish | 19 | 0 | 17 | 19 | 0.00 | 0.00 | 0.00 |
| **all** | **1,252** | **162** | **187** | **1,090** | **0.46** | **0.13** | **0.20** |

**YOLO11n on the Brackish test split** (50 epochs, seed 0)

| training set | images | labels | mAP50 | mAP50-95 | precision | recall |
|---|---|---|---|---|---|---|
| A_human | 100 | human | 0.465 | 0.258 | 0.635 | 0.427 |
| B_qwen | 500 | Qwen only | 0.194 | 0.109 | 0.428 | 0.184 |
| C_human_plus_qwen | 600 | 100 human + 500 Qwen | 0.432 | 0.255 | 0.541 | 0.390 |
| D_oracle | 600 | all human (upper bound) | 0.812 | 0.524 | 0.896 | 0.734 |

**Conclusion:** Zero-shot Qwen3-VL-4B pseudo-labels did not help. Qwen found only 13% of the 1,252 annotated animals and none of the 405 crabs, the largest class. Its precision is moderate (0.46), but low recall means most animals in the pseudo-labelled frames are treated as background during training. As a result, YOLO trained on Qwen labels alone (B) reaches only 0.194 mAP50, and adding them to the 100 human frames (C, 0.432) is slightly below human labels alone (A, 0.465). The oracle (D, 0.812) shows that more correctly labelled frames help a lot, so the 0.35 mAP50 gap is a label-quality problem that these pseudo-labels do not close. 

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
