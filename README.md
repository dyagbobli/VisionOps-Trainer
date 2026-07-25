# DRAFE — Domain-Robust Asymmetric Fusion Ensemble

Reference implementation of **DRAFE**, the asymmetric detection-ensemble method for **AI City
Challenge 2026, Track 6** (cross-city domain generalization for fine-grained traffic-object
detection).

Where symmetric fusion (WBF and friends) clusters overlapping predictions without distinguishing
between models, DRAFE assigns **asymmetric roles**: one detector is the **anchor** and defines the
hypothesis space, the rest are **support** detectors that refine its localization and recover objects
it missed. The paper explains why; this repository is how to run it.

**Ensemble members** — order and `α` come from paper Tab. 2, and are what you pass to `--models`:

| Role | Detector | Checkpoint | `α` |
|------|----------|------------|-----|
| **Anchor** (`LW-X_A`) | LW-DETR XLarge-A | `pretrained_models/lw-detr-xlarge-a.zip` | `0.42` |
| **Support** (`LW-X_B`) | LW-DETR XLarge-B | `pretrained_models/lw-detr-xlarge-b.zip` | `0.32` |
| **Support** (`RF-B`) | RF-DETR Base | `pretrained_models/rfdetr-base.zip` | `0.26` |

> **⬇️ The checkpoints are not in this repository** — they exceed GitHub's 100 MB file limit.
> Download all three from the [**Releases**](../../releases) page into `pretrained_models/`.

## Install

Targets **Python 3.12** (`>=3.10` works; **avoid 3.13+** — no wheel for the pinned CUDA torch).

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1
grep -Ev "^pywin32" requirements.txt > requirements_linux.txt   # Linux/macOS only: pywin32 has no wheel
pip install -r requirements_linux.txt                   # Windows: pip install -r requirements.txt
pip install -e . --no-deps && pip install "cython>=3.0.0"
python -c "import torch; print('cuda', torch.cuda.is_available())"   # expect True
```

## Run the ensemble

```bash
DRAFE="lwdetr:lw-detr-xlarge-a.zip:0.42,lwdetr:lw-detr-xlarge-b.zip:0.32,rfdetr:rfdetr-base.zip:0.26"

# score every constituent and the fusion side by side on a labeled split
python scripts/ensemble_eval.py --models "$DRAFE" --eval-split validation \
    --dataset-path .data/datasets/eccv-cross-city

# hidden test split: no scoring, writes the fused predictions artifact
python scripts/ensemble_eval.py --models "$DRAFE" --eval-split test --save-predictions \
    --dataset-path .data/datasets/eccv-cross-city
```

**The first model in `--models` is the anchor**; every model after it is a support detector. Any
number of support detectors works. `α` should sum to 1.0 (a warning is logged otherwise).

**Every fusion hyperparameter already defaults to the paper's Tab. 2 value**, so the command above
*is* the paper's configuration — flags below are only for deviating from it.

`scripts/ensemble_eval.py` is eval-only: it runs inference with each checkpoint, fuses, and scores or
saves. It trains nothing, so a run produces predictions, not checkpoints. One model is held in memory
at a time, so the ensemble runs on a single GPU regardless of constituent size.

### Paper → code

Read the paper for *why*; this is for finding the *what* when you modify it. All of it lives in
[`scripts/ensemble_eval.py`](scripts/ensemble_eval.py).

| Paper | Does | Function | Flag |
|-------|------|----------|------|
| §3.5 | Each anchor claims ≤1 same-class box per support detector, `IoU ≥ τ_f`, removed from `U_k` (one-to-one) | `_anchor_fusion` | `--iou` |
| §3.6 | Coordinate fusion over group `G_a`, weight `w_m = α_m·s_m`, corner form, clipped to the image | `_fuse_group` · `_clip_to_image` | `--models` (α) |
| §3.7 | `ŝ = min{1, s_max·[1 + λ(\|G_a\|−1)]}` — bonus per *additional* agreeing detector | `_fuse_group` | `--agreement-bonus` |
| §3.8 | CHR: every box left in any `U_k` kept, scaled by `γ_k` | `_anchor_fusion` | `--unique-conf-scale` |
| §3.9 | Pool, sort by recalibrated confidence, truncate to `K` | `_anchor_fusion` | `--max-boxes-per-image` |

No post-fusion threshold and no NMS — false positives are controlled by weighting and calibration,
not pruning.

### Flags

| Flag | Paper | Default | Meaning |
|------|-------|---------|---------|
| `--models` | `α_m` | *required* | `family:weightfile[:alpha],…` — **anchor first**. `weightfile` is a name under `pretrained_models/`. |
| `--iou` | `τ_f` | `0.55` | Same-class anchor↔support match threshold. |
| `--agreement-bonus` | `λ` | `0.03` | Agreement bonus, applied **per additional agreeing detector**. |
| `--unique-conf-scale` | `γ_k` | `0.97` | Confidence multiplier for unmatched support boxes (CHR). |
| `--max-boxes-per-image` | `K` | `300` | Final detection budget per image. |
| `--threshold` | — | `0.0` | Per-model inference threshold; `0` preserves maximum recall. |
| `--skip-thr` | — | `0.0` | Pre-fusion score floor; `0` disables filtering. |
| `--no-add-unique-support-boxes` | — | *(CHR on)* | Disables §3.8 entirely. |
| `--eval-split` | — | `validation` | `train` · `validation` · `test`. |
| `--samples` | — | *(all)* | Limit to N images — smoke test only; scores are **not** comparable. |
| `--dataset-path` | — | *(none)* | Local native `HafniaDataset` dir. Omit on the Hafnia platform (dataset is mounted). |
| `--save-predictions` | — | `false` | Write fused predictions even with no ground truth. |

## Applying DRAFE to your own detectors

The fusion is model-agnostic — it consumes per-model COCO detections and knows nothing about the
architectures. Either point `--models` at your own checkpoints, or lift `_anchor_fusion` out
directly; it takes plain `[{image_id, category_id, bbox, score}]` lists, one per model, anchor first:

```python
fused = _anchor_fusion(
    coco_gt=coco_gt,                     # needs .getImgIds() and .loadImgs() for image sizes
    per_model=[anchor_dets, support_b_dets, support_r_dets],
    weights=[0.42, 0.32, 0.26],          # alpha per model, same order
    iou=0.55, skip_thr=0.0, unique_conf_scales=[0.97],
    agreement_bonus=0.03, max_boxes_per_image=300,
    add_unique_support_boxes=True,
)
```

`PREDICTORS` in the same file holds the per-family inference adapters if you want to add an
architecture.

## Verify it works

The platform serves a **300-image sample** of the Track 6 dataset through the API, so you can
exercise the entire path locally before spending a cloud job:

```bash
hafnia dataset download eccv-cross-city     # ~815 MB -> .data/datasets/eccv-cross-city
python scripts/ensemble_eval.py --models "$DRAFE" --eval-split validation \
    --dataset-path .data/datasets/eccv-cross-city
```

Every run prints a fusion line. **Read it — it is the only signal that fusion did anything:**

```
fusion: anchors by |G_a| = 1:3099, 2:3205, 3:2396 | CHR recovered 9396 | top-K dropped 9396 | kept 8700 (300.0/image)
```

`|G_a| = 1` counts anchors no support detector matched, `2` matched by one, `3` by both. **If almost
everything is `1`, matching is failing** — `τ_f` too high, or the constituents disagree on class
order — and nothing else would tell you, because the output still looks plausible (it degenerates to
anchor + CHR). A warning fires if nothing matched.

> **Class order is a positional contract.** Predictions map the *checkpoint's* `class_idx` straight
> onto the *dataset's* category list. If the two orderings disagree, every box is silently relabeled
> and mAP collapses with no error. The script compares them at startup and warns — read that warning
> before trusting a run on a dataset you haven't used before.

## Deploy to Hafnia

Track 6 runs as managed jobs on the Hafnia platform, which mounts the dataset and caps uploads at
2 GB. Build the slim, dataset-free package:

```bash
python scripts/build_ensemble_package.py --drafe --save-predictions
#   -> VisionOps_DRAFE_Ensemble.zip
```

`--drafe` is shorthand for the paper's three constituents; pass `--anchor` / `--support`
(`family:path[:alpha]`, `--support` repeated) for your own. The builder swaps `pretrained_models/`
for a slim staging set, refreshes the launch schema, and **always restores the original directory**,
including on failure. On success it prints the exact command and form fields to use on the New
Experiment page.

Omit `--dataset-path` on the platform — the mounted dataset wins.

## Retraining a constituent

`scripts/train.py` trains either family from a stock or custom checkpoint. Both scale only under
`torchrun`; `--batch-size` is per-GPU.

```bash
python scripts/download_pretrained.py --list                # what's present vs missing
python scripts/download_pretrained.py --only lwdetr:xlarge

torchrun --nproc_per_node=2 scripts/train.py --model lwdetr \
    --weights pretrained_models/LWDETRXLarge.zip \
    --dataset-path .data/datasets/eccv-cross-city --epochs 5 --batch-size 1
```

Train each constituent **independently**, from its own pretrained initialization — the roles and the
per-component ablations both depend on the members having distinct optimization histories. The
paper's schedules (§4.3): LW-DETR XLarge-A **5 epochs**, XLarge-B **2 epochs**, both AdamW `5e-4`
batch 1; RF-DETR Base **2 epochs**, AdamW `1e-4` batch 4 with 4-step gradient accumulation.

`scripts/ensemble_train_eval.py` does train-then-fuse in a single Hafnia run.

> `pretrained_models/` ships only the three DRAFE checkpoints — no stock variants. `train.py` also
> carries D-FINE and YOLO backends left over from the pre-DRAFE architecture search; they ship no
> weights and are in no DRAFE configuration.

## Repository layout

```
scripts/  ensemble_eval.py            <- DRAFE fusion (eval-only)
          ensemble_train_eval.py      <- train the constituents, then fuse
          build_ensemble_package.py   <- build the deployable ensemble .zip
          train.py · download_pretrained.py · prepare_data.py · collect_submission.py
src/trainer_object_detection/   data prep + per-family runners + gpu_utils
src/trainer_lwdetr/             vendored LW-DETR adapter
third_party/LW-DETR/            vendored LW-DETR source (Apache-2.0)
pretrained_models/              the three checkpoints (NOT in git — see Releases)
.data/datasets/                 datasets (NOT in git — too large)
```

## Notes

- **CUDA torch** is pinned in `requirements.txt`; never `uv sync` without re-applying it.
- **The LW-DETR deformable-attention op** needs `nvcc`. Without it you get a pure-PyTorch fallback —
  correct, just slower.
- **Two constituents share a family**, so per-model metrics are keyed by *role* (`anchor/mAP`,
  `support1/mAP`, `support2/mAP`), not by family name.
- **`model-*.tar.gz` vs `outputs-*.tar.gz`** — the first holds checkpoints, the second predictions
  only. Verify before treating a download as weights.

## Citation

```bibtex
@inproceedings{drafe2026,
  title     = {Domain-Robust Asymmetric Fusion of Heterogeneous Detection Transformers},
  author    = {{TODO: author list}},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026},
  note      = {AI City Challenge 2026, Track 6},
}
```

## License

Released under the [MIT License](LICENSE). Vendors [LW-DETR](third_party/LW-DETR/) (**Apache-2.0**,
see its `LICENSE`); RF-DETR is consumed as a dependency under its upstream license — check it before
redistributing trained weights.
