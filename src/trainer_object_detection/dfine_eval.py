"""D-FINE evaluation: COCO mAP on a split using torchmetrics.

Runs the trained model over a split, decodes predictions with
`processor.post_process_object_detection` (boxes -> absolute xyxy in original image size),
and scores against ground truth with `MeanAveragePrecision` (mAP@[.5:.95], mAP@.5, per-class AP).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from transformers import AutoImageProcessor, DFineForObjectDetection

from trainer_object_detection.dfine_data import SPLIT_DIRS, CocoDetectionDataset, class_names


def _gt_to_xyxy(annotations: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """COCO [x,y,w,h] (abs px) ground truth -> (boxes xyxy, labels)."""
    boxes, labels = [], []
    for a in annotations:
        x, y, w, h = a["bbox"]
        boxes.append([x, y, x + w, y + h])
        labels.append(a["category_id"])
    if not boxes:
        return torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.long)
    return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def evaluate(
    model_dir: Path = Path(".data/experiments/dfine"),
    prepared_dir: Path = Path(".data/prepared/dfine"),
    split: str = "test",
    batch_size: int = 8,
    score_threshold: float = 0.0,  # 0.0 -> let mAP integrate over all recall levels
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = class_names(prepared_dir)
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = DFineForObjectDetection.from_pretrained(model_dir).to(device).eval()

    dataset = CocoDetectionDataset(prepared_dir, split)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=list)
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)

    for batch in loader:
        images = [img for img, _ in batch]
        targets = [tgt for _, tgt in batch]
        target_sizes = torch.tensor([[img.size[1], img.size[0]] for img in images])  # (H, W)

        enc = processor(images=images, return_tensors="pt").to(device)
        outputs = model(**enc)
        results = processor.post_process_object_detection(
            outputs, threshold=score_threshold, target_sizes=target_sizes
        )

        preds = [{"boxes": r["boxes"].cpu(), "scores": r["scores"].cpu(), "labels": r["labels"].cpu()} for r in results]
        gts = []
        for tgt in targets:
            boxes, labels = _gt_to_xyxy(tgt["annotations"])
            gts.append({"boxes": boxes, "labels": labels})
        metric.update(preds, gts)

    res = metric.compute()
    print(f"\n=== D-FINE eval on '{split}' ({len(dataset)} images) ===")
    print(f"mAP@[.5:.95]: {res['map'].item():.4f}")
    print(f"mAP@.50     : {res['map_50'].item():.4f}")
    print(f"mAP@.75     : {res['map_75'].item():.4f}")
    # per-class AP (classes present in this split, in label order)
    per_class = res.get("map_per_class")
    classes_present = res.get("classes")
    if per_class is not None and per_class.ndim > 0:
        print("per-class AP@[.5:.95]:")
        for cls_id, ap in zip(classes_present.tolist(), per_class.tolist()):
            print(f"  {names[cls_id]:32s} {ap:.4f}")
    return res
