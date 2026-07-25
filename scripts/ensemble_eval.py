"""DRAFE eval-only entrypoint: run the constituent detectors on a labeled split, fuse them with
Domain-Robust Asymmetric Fusion, and log individual + ensemble metrics to Hafnia. NO training.

This implements paper Algorithm 1 / §3.5-3.9. The **first** model in ``--models`` is the anchor
(``LW-X_A``); every model after it is a support detector ``k``. Per image, per anchor detection:

  §3.5  anchor-conditioned class-consistent matching — each anchor claims at most ONE still-unused
        detection per support detector k (exact class identity, IoU >= tau_f), removed from U_k
  §3.6  reliability-weighted coordinate fusion over the matched group G_a, w_m = alpha_m * s_m
  §3.7  agreement-aware recalibration, s_hat = min{1, s_max * [1 + lambda*(|G_a| - 1)]}
  §3.8  complementary hypothesis recovery — every detection left in U_k kept, scaled by gamma_k
  §3.9  budgeted selection — pool, sort by recalibrated confidence, keep top-K

Fusion needs no labels, so on Hafnia we run inference-only on a *labeled* split (``validation`` by
default — the test split is hidden/unlabeled) and report, side by side:

  * each constituent's own COCO mAP (so you can see which detectors help), and
  * the DRAFE ensemble's COCO mAP (which should beat the best single model).

Models are passed as ``--models 'family:weightfile:alpha,...'`` where ``weightfile`` is a name under
``pretrained_models/`` (dfine: HF dir, yolo: .pt, rfdetr/lwdetr: Hafnia .zip) and ``alpha`` is the
detector's reliability coefficient. The paper's Tab. 2 configuration, anchor first:

    python scripts/ensemble_eval.py --models \
        "lwdetr:lw-detr-xlarge-a.zip:0.42,lwdetr:lw-detr-xlarge-b.zip:0.32,rfdetr:rfdetr-base.zip:0.26"

One model is held in memory at a time (load -> run over all images -> free), so the ensemble runs on
a single GPU regardless of constituent size.
"""

import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Annotated, Optional

import torch
from cyclopts import App, Parameter
from hafnia import utils as hafnia_utils
from hafnia.dataset.dataset_names import SplitName
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.dataset.primitives import Bbox
from hafnia.experiment import HafniaLogger
from hafnia.log import user_logger
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PRETRAINED = Path("pretrained_models")
METRIC_NAMES = ["mAP", "mAP_50", "mAP_75", "mAP_s", "mAP_m", "mAP_l",
                "AR@1", "AR@10", "AR@100", "AR_s", "AR_m", "AR_l"]

app = App(name="ensemble_eval", help="Eval-only DRAFE ensemble: log per-model + ensemble metrics.")


# --- per-family predictors: each returns COCO detections [{image_id, category_id, bbox xywh, score}]
def _predict_dfine(weights, coco, images_dir, cat_ids, thr, device):
    from transformers import AutoImageProcessor, DFineForObjectDetection

    proc = AutoImageProcessor.from_pretrained(weights)
    model = DFineForObjectDetection.from_pretrained(weights).to(device).eval()
    out = []
    with torch.no_grad():
        for img_id in coco.getImgIds():
            info = coco.loadImgs(img_id)[0]
            im = Image.open(_img(images_dir, info["file_name"])).convert("RGB")
            enc = proc(images=im, return_tensors="pt").to(device)
            res = proc.post_process_object_detection(
                model(**enc), threshold=thr, target_sizes=torch.tensor([[im.size[1], im.size[0]]]))[0]
            for box, score, label in zip(res["boxes"].cpu(), res["scores"].cpu(), res["labels"].cpu()):
                if int(label) >= len(cat_ids):  # model head wider than the eval class set
                    continue
                x1, y1, x2, y2 = box.tolist()
                out.append(_det(img_id, cat_ids[int(label)], x1, y1, x2 - x1, y2 - y1, float(score)))
    del model
    return out


def _predict_yolo(weights, coco, images_dir, cat_ids, thr, device):
    from ultralytics import YOLO

    model = YOLO(weights)
    out = []
    for img_id in coco.getImgIds():
        info = coco.loadImgs(img_id)[0]
        r = model.predict(str(_img(images_dir, info["file_name"])), conf=thr, device=device, verbose=False)[0]
        for box, score, cls in zip(r.boxes.xyxy.cpu(), r.boxes.conf.cpu(), r.boxes.cls.cpu()):
            if int(cls) >= len(cat_ids):
                continue
            x1, y1, x2, y2 = box.tolist()
            out.append(_det(img_id, cat_ids[int(cls)], x1, y1, x2 - x1, y2 - y1, float(score)))
    del model
    return out


def _predict_wrapped(family, weights, coco, images_dir, cat_ids, thr, device):
    """rfdetr / lwdetr via the trainer package's WrappedModel (Hafnia .zip checkpoint)."""
    import numpy as np

    if family == "rfdetr":
        from trainer_object_detection.wrapped_model import InferenceConfig, WrappedModel
    else:
        from trainer_lwdetr import lwdetr_config
        from trainer_lwdetr.wrapped_model import InferenceConfig, WrappedModel

        lwdetr_config.ensure_lwdetr_on_path()
    wm = WrappedModel.load_model(str(weights), inference_config=InferenceConfig(threshold=thr, compile=False))
    out = []
    for img_id in coco.getImgIds():
        info = coco.loadImgs(img_id)[0]
        im = np.array(Image.open(_img(images_dir, info["file_name"])).convert("RGB"))
        h, w = im.shape[:2]
        for b in wm.predict(im):
            if b.class_idx >= len(cat_ids):
                continue
            out.append(_det(img_id, cat_ids[b.class_idx], b.top_left_x * w, b.top_left_y * h,
                            b.width * w, b.height * h, float(b.confidence)))
    del wm
    return out


PREDICTORS = {"dfine": _predict_dfine, "yolo": _predict_yolo,
              "rfdetr": lambda *a: _predict_wrapped("rfdetr", *a),
              "lwdetr": lambda *a: _predict_wrapped("lwdetr", *a)}

_IMG_INDEX: dict[str, dict[str, Path]] = {}


def _img(images_dir, file_name: str) -> Path:
    direct = Path(images_dir) / file_name
    if direct.exists():
        return direct
    root = str(images_dir)
    if root not in _IMG_INDEX:
        exts = (".png", ".jpg", ".jpeg")
        _IMG_INDEX[root] = {p.name: p for p in Path(images_dir).rglob("*") if p.suffix.lower() in exts}
    found = _IMG_INDEX[root].get(Path(file_name).name)
    if found is None:
        raise FileNotFoundError(f"image '{file_name}' not found under {images_dir}")
    return found


def _model_class_names(weights: Path) -> Optional[list[str]]:
    """Class list a Hafnia .zip checkpoint was trained with, in the model's own index order.

    Returns None for families whose weights aren't a Hafnia archive (dfine dir, yolo .pt).
    """
    import zipfile

    if weights.suffix.lower() != ".zip" or not weights.is_file():
        return None
    try:
        with zipfile.ZipFile(weights) as z:
            cfg = json.loads(z.read("model_config.json"))
        return [c["name"] for c in cfg["task"]["classes"]]
    except (KeyError, ValueError, OSError, zipfile.BadZipFile):
        return None


def _check_class_alignment(label: str, weights: Path, dataset_classes: list[str]) -> None:
    """Predictions map the MODEL's class_idx straight onto the DATASET's category list, so the two
    orderings must agree position-for-position. A mismatch silently relabels every box — mAP
    collapses with no error anywhere — so say so loudly before spending an inference pass on it.
    """
    model_classes = _model_class_names(weights)
    if model_classes is None:
        return
    if len(model_classes) != len(dataset_classes):
        user_logger.warning(
            f"{label}: checkpoint has {len(model_classes)} classes but the dataset task has "
            f"{len(dataset_classes)}. Detections with class_idx >= {len(dataset_classes)} are "
            "DROPPED; the rest may be mislabeled."
        )
        return
    mismatched = [(i, m, d) for i, (m, d) in enumerate(zip(model_classes, dataset_classes)) if m != d]
    if mismatched:
        preview = "; ".join(f"[{i}] model='{m}' dataset='{d}'" for i, m, d in mismatched[:4])
        user_logger.warning(
            f"{label}: class names differ from the dataset task at {len(mismatched)}/"
            f"{len(dataset_classes)} positions — {preview}"
            + (" ..." if len(mismatched) > 4 else "")
            + ". Predictions are mapped BY POSITION, so this is only safe if the orderings still "
            "correspond (e.g. a pure naming difference). If the order differs, every box is "
            "mislabeled."
        )


def _det(image_id, category_id, x, y, w, h, score) -> dict:
    return {"image_id": int(image_id), "category_id": int(category_id),
            "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)], "score": round(score, 5)}


def _score(coco_gt: COCO, dets: list[dict]) -> dict:
    """COCOeval(bbox) over an in-memory detections list -> {metric: value} (zeros if empty)."""
    if not dets:
        return {m: 0.0 for m in METRIC_NAMES}
    coco_gt.dataset.setdefault("info", {})
    coco_gt.dataset.setdefault("licenses", [])
    coco_dt = coco_gt.loadRes(dets)
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    with redirect_stdout(io.StringIO()):
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return {name: float(v) for name, v in zip(METRIC_NAMES, ev.stats)}


def _iou_xywh(a: dict, b: dict) -> float:
    """IoU for two COCO detections whose bbox is absolute [x, y, width, height]."""
    ax, ay, aw, ah = (float(v) for v in a["bbox"])
    bx, by, bw, bh = (float(v) for v in b["bbox"])
    ax2, ay2 = ax + max(0.0, aw), ay + max(0.0, ah)
    bx2, by2 = bx + max(0.0, bw), by + max(0.0, bh)
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, aw) * max(0.0, ah)
    area_b = max(0.0, bw) * max(0.0, bh)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _fuse_group(group: list[tuple[dict, float]], agreement_bonus: float) -> dict:
    """Paper §3.6 + §3.7 over one matched group ``G_a``.

    ``group`` is ``[(detection, alpha_m)]`` with the anchor first, so ``len(group) == |G_a|``.

    §3.6  w_m = alpha_m * s_m; the fused box is that weighted average taken in corner form
          (x1, y1, x2, y2). Clipping to the image happens once over the pooled output in
          ``_anchor_fusion`` — detectors emit boxes past the border, so the group average can be
          out of range too.
    §3.7  s_hat = min{1, s_max * [1 + lambda * (|G_a| - 1)]}, i.e. the group maximum plus a
          bonus per *additional* agreeing detector. With |G_a| = 1 (an unmatched anchor) the
          factor is exactly 1, so an anchor with no support passes through unchanged.
    """
    anchor = group[0][0]
    acc = [0.0, 0.0, 0.0, 0.0]
    total = 0.0
    s_max = 0.0
    for det, alpha in group:
        s = float(det.get("score", 0.0))
        w = max(s * float(alpha), 1e-12)
        x, y, bw, bh = (float(v) for v in det["bbox"])
        for i, corner in enumerate((x, y, x + bw, y + bh)):
            acc[i] += w * corner
        total += w
        s_max = max(s_max, s)

    x1, y1, x2, y2 = (v / total for v in acc)
    score = min(1.0, s_max * (1.0 + float(agreement_bonus) * (len(group) - 1)))
    return _det(anchor["image_id"], anchor["category_id"], x1, y1,
                max(0.0, x2 - x1), max(0.0, y2 - y1), score)


def _anchor_fusion(coco_gt: COCO, per_model: list[list[dict]], weights: list[float],
                   iou: float, skip_thr: float, unique_conf_scales: list[float],
                   agreement_bonus: float, max_boxes_per_image: int,
                   add_unique_support_boxes: bool, stats: Optional[dict] = None) -> list[dict]:
    """DRAFE fusion — paper Algorithm 1, generalized over any number of support detectors.

    ``per_model[0]`` is the anchor ``LW-X_A``; ``per_model[1:]`` are the support detectors ``k``,
    each with its own set of still-unused detections ``U_k``. Anchor detections are processed from
    highest to lowest confidence; each one greedily claims at most one unused same-class detection
    per support detector with IoU >= ``iou`` (removed from that ``U_k``, so the assignment is
    one-to-one *per detector*). The matched group is fused by ``_fuse_group``. Everything left in
    any ``U_k`` is recovered with its own ``gamma_k`` (CHR, §3.8). No cross-class suppression, no
    post-fusion threshold, no NMS — only the top-K budget (§3.9).

    Pass a dict as ``stats`` to collect fusion diagnostics (group-size histogram, CHR count, how
    many candidates the top-K budget discarded) — without them a misconfigured tau_f looks
    identical to a working run.
    """
    if len(per_model) < 2:
        raise ValueError("DRAFE fusion needs the anchor plus at least one support detector.")
    if len(weights) != len(per_model):
        raise ValueError("One reliability coefficient (alpha) per model is required.")
    if max_boxes_per_image <= 0:
        raise ValueError("max_boxes_per_image must be greater than zero.")
    if agreement_bonus < 0.0:
        raise ValueError("agreement_bonus must be non-negative.")

    n_support = len(per_model) - 1
    gammas = [float(g) for g in unique_conf_scales]
    if len(gammas) == 1:  # a single gamma broadcasts to every support detector (the paper's case)
        gammas = gammas * n_support
    if len(gammas) != n_support:
        raise ValueError(f"Expected 1 or {n_support} CHR confidence scales, got {len(gammas)}.")
    if any(g < 0.0 for g in gammas):
        raise ValueError("CHR confidence scales must be non-negative.")

    image_sizes = {im["id"]: (float(im["width"]), float(im["height"]))
                   for im in coco_gt.loadImgs(coco_gt.getImgIds())}
    anchor_by_image = _group_by_image(per_model[0])
    support_by_image = [_group_by_image(dets) for dets in per_model[1:]]
    anchor_alpha = float(weights[0])
    support_alphas = [float(w) for w in weights[1:]]
    fused_all: list[dict] = []
    # group_sizes[n] = number of anchors whose |G_a| was n+1 (index 0 = anchor matched by nobody)
    group_sizes = [0] * (n_support + 1)
    n_chr = 0
    n_truncated = 0

    for img_id in coco_gt.getImgIds():
        anchors = sorted((d for d in anchor_by_image.get(img_id, [])
                          if float(d.get("score", 0.0)) >= skip_thr),
                         key=lambda d: float(d.get("score", 0.0)), reverse=True)
        # U_k: the still-unused detections of each support detector, one list per detector.
        unused = [[d for d in by_image.get(img_id, []) if float(d.get("score", 0.0)) >= skip_thr]
                  for by_image in support_by_image]
        claimed: list[set[int]] = [set() for _ in unused]
        image_outputs: list[dict] = []

        for anchor in anchors:
            group = [(anchor, anchor_alpha)]
            for k, supports in enumerate(unused):  # Algorithm 1 line 6: for each support detector k
                best_idx = None
                best_iou = 0.0
                for idx, support in enumerate(supports):
                    if idx in claimed[k]:
                        continue
                    if int(support["category_id"]) != int(anchor["category_id"]):
                        continue
                    overlap = _iou_xywh(anchor, support)
                    if overlap >= iou and overlap > best_iou:
                        best_idx, best_iou = idx, overlap
                if best_idx is not None:
                    claimed[k].add(best_idx)
                    group.append((supports[best_idx], support_alphas[k]))
            group_sizes[len(group) - 1] += 1
            image_outputs.append(_fuse_group(group, agreement_bonus))

        if add_unique_support_boxes:  # §3.8 CHR, over every support detector's leftovers
            for k, supports in enumerate(unused):
                for idx, support in enumerate(supports):
                    if idx in claimed[k]:
                        continue
                    recovered = dict(support)
                    recovered["score"] = round(
                        min(1.0, float(recovered.get("score", 0.0)) * gammas[k]), 5)
                    image_outputs.append(recovered)
                    n_chr += 1

        img_w, img_h = image_sizes.get(img_id, (0.0, 0.0))
        if img_w > 0.0 and img_h > 0.0:
            image_outputs = [_clip_to_image(d, img_w, img_h) for d in image_outputs]

        image_outputs.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
        n_truncated += max(0, len(image_outputs) - max_boxes_per_image)
        fused_all.extend(image_outputs[:max_boxes_per_image])

    if stats is not None:
        stats.update(group_sizes=group_sizes, chr_boxes=n_chr, truncated=n_truncated,
                     fused_boxes=len(fused_all))
    return fused_all


def _clip_to_image(det: dict, width: float, height: float) -> dict:
    """Clip a COCO xywh detection to the image (paper §3.6 / §3.10).

    Constituent detectors legitimately predict boxes that run past the border, and both fusion and
    CHR pass those through unchanged — so without this the exported normalized coordinates land
    outside [0, 1] (observed: x as low as -0.032, height up to 1.066). Applied once over the pooled
    per-image output so it covers fused and recovered boxes alike.
    """
    x, y, w, h = (float(v) for v in det["bbox"])
    x1 = min(max(x, 0.0), width)
    y1 = min(max(y, 0.0), height)
    x2 = min(max(x + w, 0.0), width)
    y2 = min(max(y + h, 0.0), height)
    det["bbox"] = [round(x1, 2), round(y1, 2), round(max(0.0, x2 - x1), 2), round(max(0.0, y2 - y1), 2)]
    return det


def _group_by_image(dets: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for d in dets:
        out.setdefault(d["image_id"], []).append(d)
    return out


def _parse_models(spec: str) -> list[tuple[str, Path, float]]:
    models = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) < 2:
            raise SystemExit(f"Bad model spec '{item}'. Use family:weightfile[:alpha].")
        family, wfile = parts[0], parts[1]
        weight = float(parts[2]) if len(parts) > 2 else 1.0
        if family not in PREDICTORS:
            raise SystemExit(f"Unknown family '{family}'. Choose from {list(PREDICTORS)}.")
        if weight < 0.0:
            raise SystemExit(f"Reliability coefficient alpha must be non-negative, got {weight}.")
        models.append((family, PRETRAINED / wfile, weight))
    if not models:
        raise SystemExit("No models given. Use --models 'family:weightfile:alpha,...'.")
    return models


@app.default
def main(
    models: Annotated[str, Parameter(help="'family:weightfile:alpha,...' — ANCHOR FIRST, then the "
                                          "support detectors (weightfile under pretrained_models/)")],
    eval_split: Annotated[str, Parameter(help="Labeled split to score on")] = "validation",
    samples: Annotated[Optional[int], Parameter(help="Limit the eval split to N images (smoke test); "
                                                     "omit to use the whole split")] = None,
    iou: Annotated[float, Parameter(help="Fusion IoU threshold tau_f for same-class anchor/support matching")] = 0.55,
    skip_thr: Annotated[float, Parameter(help="Optional pre-fusion score floor; 0 disables filtering")] = 0.0,
    threshold: Annotated[float, Parameter(help="Per-model inference threshold; 0 preserves maximum recall")] = 0.0,
    unique_conf_scale: Annotated[float, Parameter(help="CHR confidence scale gamma_k for unmatched support boxes")] = 0.97,
    agreement_bonus: Annotated[float, Parameter(help="Agreement bonus lambda, applied per ADDITIONAL agreeing detector")] = 0.03,
    max_boxes_per_image: Annotated[int, Parameter(help="Final detection budget K per image")] = 300,
    add_unique_support_boxes: Annotated[bool, Parameter(help="Enable Complementary Hypothesis Recovery "
                                                             "(§3.8); false drops all unmatched support boxes")] = True,
    project_name: Annotated[str, Parameter(help="Hafnia project/run name")] = "ensemble-eval",
    dataset_path: Annotated[
        Optional[str],
        Parameter(help="Local native HafniaDataset dir to eval on (e.g. .data/datasets/visionops-custom-hidden). "
                       "Ignored on the platform (mounted dataset is used). Omit -> eccv-cross-city locally."),
    ] = None,
    save_predictions: Annotated[
        bool,
        Parameter(help="Also write the fused (+ per-model) predictions to the experiment artifacts as COCO "
                       "JSON. Works even when the split has no GT (e.g. hidden test) - it just skips scoring."),
    ] = False,
) -> dict:
    specs = _parse_models(models)
    if len(specs) < 2:
        raise SystemExit("DRAFE needs at least two models: the anchor first, then one or more "
                         "support detectors.")
    if abs(sum(w for _f, _p, w in specs) - 1.0) > 1e-6:
        user_logger.warning("Reliability coefficients do not sum to 1.0. Coordinate weighting still "
                            "works, but the paper's configuration is (0.42, 0.32, 0.26).")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} | {len(specs)} models | eval split='{eval_split}'")
    print(f"fusion=DRAFE | anchor={specs[0][0]}:{specs[0][1].name} | "
          f"{len(specs) - 1} support detector(s): "
          + ", ".join(f"{f}:{p.name}" for f, p, _w in specs[1:]))
    print("alpha: " + ", ".join(f"{p.name}={w:.3f}" for _f, p, w in specs) +
          f" | tau_f={iou:.3f} | gamma={unique_conf_scale:.3f} | "
          f"lambda={agreement_bonus:.3f}/extra detector | K={max_boxes_per_image}")

    logger = HafniaLogger(project_name=project_name)
    if hafnia_utils.is_hafnia_cloud_job():
        dataset = HafniaDataset.from_path(hafnia_utils.get_dataset_path_in_hafnia_cloud())
    elif dataset_path:  # local eval on a native dataset dir (e.g. a custom build)
        dataset = HafniaDataset.from_path(Path(dataset_path))
    else:
        dataset = HafniaDataset.from_name("eccv-cross-city", version="1.0.0")

    _splits = {"train": SplitName.TRAIN, "val": SplitName.VAL, "validation": SplitName.VAL,
               "test": SplitName.TEST}
    split_enum = _splits.get(eval_split.lower())
    if split_enum is None:
        raise SystemExit(f"Unknown --eval-split '{eval_split}'. Use train | validation | test.")
    eval_ds = dataset.create_split_dataset(split_name=split_enum)
    if samples is not None:
        if samples <= 0:
            raise SystemExit("--samples must be greater than zero.")
        # Applied AFTER the split, so --samples N means N *eval* images regardless of split sizes.
        eval_ds = eval_ds.select_samples(n_samples=samples)
        user_logger.warning(f"--samples {samples}: smoke run on a subset of '{eval_split}'. "
                            "The reported mAP is NOT comparable to a full-split score.")
    task = dataset.info.get_tasks_by_primitive(Bbox)[0]

    # Export the eval split to roboflow COCO (images + _annotations.coco.json) for GT + scoring.
    coco_dir = Path(tempfile.mkdtemp(prefix="ensemble_eval_"))
    eval_ds.to_coco_format(coco_dir, task_name=task.name)
    gt_json = next(coco_dir.rglob("_annotations.coco.json"))
    images_dir = gt_json.parent
    coco_gt = COCO(str(gt_json))
    cat_ids = [c["id"] for c in sorted(coco_gt.loadCats(coco_gt.getCatIds()), key=lambda c: c["id"])]
    # to_coco_format writes a placeholder annotation (bbox=[None,...]) for every image with no boxes.
    # Drop those "ghost" annotations so the GT count is real and COCOeval isn't skewed by phantoms
    # (mirrors the trainer's bbox[0] is not None check). On a hidden test this leaves 0 real GT.
    real_anns = [a for a in coco_gt.dataset.get("annotations", []) if a.get("bbox") and a["bbox"][0] is not None]
    coco_gt.dataset["annotations"] = real_anns
    coco_gt.createIndex()
    n_gt = len(real_anns)
    has_gt = n_gt > 0
    if not has_gt and not save_predictions:
        user_logger.warning(f"Split '{eval_split}' has no ground truth and --save-predictions not set; "
                            "nothing to score or save. Aborting.")
        return {}
    print(f"eval: {len(coco_gt.getImgIds())} images | {n_gt} GT boxes | {len(cat_ids)} classes | scoring={has_gt}")

    # Fail-loud on the model<->dataset class contract before burning an inference pass on it.
    dataset_classes = [c.name for c in task.classes]
    for i, (family, wpath, _w) in enumerate(specs):
        _check_class_alignment(f"{'anchor' if i == 0 else f'support{i}'} {family}:{wpath.name}",
                               wpath, dataset_classes)

    # Per-model inference (one model in memory at a time); score only if the split has GT.
    # Kept as a LIST, not a dict: DRAFE runs two LW-DETR XLarge checkpoints, so family names — and
    # even file names, if the same weight is listed twice — are not unique keys.
    per_model: list[list[dict]] = []
    weights = [w for _f, _p, w in specs]
    results: dict[str, dict] = {}
    for i, (family, wpath, weight) in enumerate(specs):
        role = "anchor" if i == 0 else f"support{i}"
        label = f"{role} {family}:{wpath.name}"
        print(f"  [run] {label} (alpha={weight}) ...")
        dets = PREDICTORS[family](str(wpath), coco_gt, images_dir, cat_ids, threshold, device)
        per_model.append(dets)
        # Boxes/image is the paper's Tab. 3 column — it says whether a detector is dense or
        # selective, which decides how much room CHR has under the top-K budget.
        per_image = len(dets) / max(1, len(coco_gt.getImgIds()))
        if has_gt:
            m = _score(coco_gt, dets)
            results[label] = m
            # Metric keys are role-scoped so the two LW-DETR constituents don't overwrite each other.
            logger.log_metric(f"{role}/mAP", m["mAP"], step=0)
            logger.log_metric(f"{role}/mAP_50", m["mAP_50"], step=0)
            print(f"        {label}: mAP={m['mAP']:.4f} mAP50={m['mAP_50']:.4f} "
                  f"({len(dets)} dets, {per_image:.2f}/image)")
        else:
            print(f"        {label}: {len(dets)} dets, {per_image:.2f}/image (no GT -> not scored)")
        if device == "cuda":
            torch.cuda.empty_cache()

    # DRAFE fusion (needs no GT); score only if GT is present.
    # Insertion order matches --models, so the first prediction list is the anchor.
    fusion_stats: dict = {}
    fused = _anchor_fusion(
        coco_gt=coco_gt,
        per_model=per_model,
        weights=weights,
        iou=iou,
        skip_thr=skip_thr,
        unique_conf_scales=[unique_conf_scale],
        agreement_bonus=agreement_bonus,
        max_boxes_per_image=max_boxes_per_image,
        add_unique_support_boxes=add_unique_support_boxes,
        stats=fusion_stats,
    )
    n_img = max(1, len(coco_gt.getImgIds()))
    sizes = fusion_stats["group_sizes"]
    print(f"\nfusion: anchors by |G_a| = " +
          ", ".join(f"{n + 1}:{c}" for n, c in enumerate(sizes)) +
          f" | CHR recovered {fusion_stats['chr_boxes']}"
          f" | top-K dropped {fusion_stats['truncated']}"
          f" | kept {fusion_stats['fused_boxes']} ({fusion_stats['fused_boxes'] / n_img:.1f}/image)")
    if sum(sizes[1:]) == 0:
        user_logger.warning("No anchor matched ANY support detection — every output is either a "
                            f"bare anchor or a CHR box. Check that tau_f ({iou}) is not too high "
                            "and that the constituents share a class ordering.")
    if has_gt:
        ens = _score(coco_gt, fused)
        results["ENSEMBLE"] = ens
        logger.log_metric("ensemble/mAP", ens["mAP"], step=0)
        logger.log_metric("ensemble/mAP_50", ens["mAP_50"], step=0)
        print("\n=== DRAFE eval summary (mAP@[.5:.95] / mAP@.50) ===")
        for name, m in results.items():
            print(f"  {name:42s} mAP={m['mAP']:.4f}  mAP50={m['mAP_50']:.4f}")
        best_single = max((m["mAP"] for k, m in results.items() if k != "ENSEMBLE"), default=0.0)
        print(f"  ensemble vs best single: {ens['mAP']:.4f} vs {best_single:.4f} "
              f"({ens['mAP'] - best_single:+.4f})")

    if save_predictions:
        _save_predictions(logger, eval_ds, coco_gt, cat_ids, task, fused)
    return results


_PRED_POSTFIX = "/predictions"


def _save_predictions(logger, eval_ds, coco_gt: COCO, cat_ids: list, task, fused: list[dict]) -> None:
    """Write the anchor-fused predictions in the **native Hafnia format** (annotations.parquet + .jsonl +
    dataset_info.json) — identical structure to a trainer's output artifact. The fused boxes are
    appended to the eval samples as a new `<task>/predictions` task (Bbox, ground_truth=False),
    mirroring `run_inference_on_dataset`, so any Hafnia tool reads them as predictions.
    """
    from hafnia.dataset.hafnia_dataset import HafniaDataset, Sample
    from hafnia.dataset.primitives import Bbox

    imgs = {im["id"]: im for im in coco_gt.loadImgs(coco_gt.getImgIds())}
    pred_task_name = f"{task.name}{_PRED_POSTFIX}"

    # Build prediction Bboxes per image file_name (normalize abs xywh via Bbox.from_coco).
    preds_by_file: dict[str, list] = {}
    for img_id, dets in _group_by_image(fused).items():
        im = imgs[img_id]
        boxes = []
        for d in dets:
            b = Bbox.from_coco(bbox=list(d["bbox"]), height=im["height"], width=im["width"])
            idx = cat_ids.index(d["category_id"])
            b.class_idx, b.class_name = idx, task.classes[idx].name
            b.confidence, b.ground_truth, b.task_name = float(d["score"]), False, pred_task_name
            boxes.append(b)
        preds_by_file[im["file_name"]] = boxes

    # Append predictions to each sample (mirror run_inference_on_dataset) + register the new task.
    pred_samples = []
    for dict_sample in eval_ds:
        sample = Sample(**dict_sample)
        fname = Path(sample.file_path).name
        # write_annotations mangles file_path to the output dir, and local datasets have no
        # remote_path — so stash the image filename in remote_path to keep a stable per-image key
        # (matches how the platform's outputs carry the content-hash filename in remote_path).
        sample.remote_path = sample.remote_path or fname
        boxes = preds_by_file.get(fname, [])
        if boxes:
            sample.append_primitives(boxes)
        pred_samples.append(sample)
    pred_info = eval_ds.info.model_copy(deep=True)
    pred_task = task.model_copy(deep=True)
    pred_task.name = pred_task_name
    pred_info.tasks.append(pred_task)
    ds_pred = HafniaDataset.from_samples_list(pred_samples, info=pred_info)

    try:
        out_dir = Path(logger._path_artifacts())
    except Exception:  # noqa: BLE001 - fall back to a local folder if the logger API differs
        out_dir = Path(".data/experiments/ensemble_predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Drop absolute-path columns before writing (mirrors scripts/train.py): write_annotations otherwise
    # tries to relativize the source images against the output dir and fails. Annotations are keyed by
    # sample, so this doesn't lose the predictions.
    from hafnia.dataset.dataset_names import SampleField
    drop_cols = [SampleField.FILE_PATH, SampleField.VIDEO_INFO, SampleField.CAMERA_INFO, SampleField.META]
    ds_pred.samples = ds_pred.samples.drop(drop_cols, strict=False)
    ds_pred.write_annotations(out_dir)
    user_logger.info(f"Saved ensemble predictions (Hafnia format) to {out_dir} "
                     f"— task '{pred_task_name}', {len(fused)} fused boxes.")


if __name__ == "__main__":
    # Emit the launch schema so the Hafnia platform surfaces this as a selectable entrypoint
    # (order=1 -> listed after train.py's order=0). Mirrors scripts/train.py.
    from hafnia.experiment.command_builder import auto_save_command_builder_schema

    from trainer_object_detection import utils

    path_launch_schema = auto_save_command_builder_schema(main, cli_tool=utils.CLI_TOOL, order=1)
    user_logger.info(f"Launch schema saved to: {path_launch_schema}")

    app()
