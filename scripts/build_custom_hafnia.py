"""Convert the predefined-split custom COCO into a native HafniaDataset (parquet).

The custom set (`.data/_custom_format_train_no_hafnia/coco`) already has train/val/test splits
(`instances_{train,val,test}2017.json` + `{train,val,test}2017/` images), so this PRESERVES those
splits (no re-stratification) and writes a Hafnia-native dataset usable with
`hafnia runc launch-local --dataset <out>` and the trainer's `cloud` source.

Two variants, via `--hide-test` (mirrors the two real-case tests):
  * default          - test labeled (score the ensemble on test locally, GT available).
  * --hide-test      - test boxes stripped in the written dataset (mirrors the Hafnia hidden test).
                       Pair with --test-gt-out to keep the private test GT for benchmarking.

Usage (from the trainer root, in the venv):
    # hidden-test variant (+ private GT) - mirrors the platform:
    python scripts/build_custom_hafnia.py --out .data/datasets/visionops-custom-hidden `
        --hide-test --test-gt-out visionops-custom_test_gt.json
    # full variant - test labeled, for local real-case scoring:
    python scripts/build_custom_hafnia.py --out .data/datasets/visionops-custom-full
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from hafnia.dataset.dataset_names import SplitName
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.dataset.hafnia_dataset_types import DatasetInfo, TaskInfo
from hafnia.dataset.primitives import Bbox

from trainer_object_detection.data_prep import SOURCE_SPLITS, TASK_NAME, _class_names, _samples_for_split


def main() -> None:
    ap = argparse.ArgumentParser(description="Predefined-split custom COCO -> native HafniaDataset.")
    ap.add_argument("--coco", type=Path, default=Path(".data/_custom_format_train_no_hafnia/coco"),
                    help="Custom COCO root (annotations/ + {train,val,test}2017/)")
    ap.add_argument("--out", type=Path, required=True, help="Output dir for the native HafniaDataset")
    ap.add_argument("--name", default="visionops-custom", help="Dataset name")
    ap.add_argument("--harmonize-names", action="store_true",
                    help="Map class names underscores->spaces (Hafnia convention)")
    ap.add_argument("--hide-test", action="store_true", help="Strip test-split boxes in the written dataset")
    ap.add_argument("--test-gt-out", type=Path, help="Write the test split's COCO GT here (original labels)")
    args = ap.parse_args()

    samples = []
    class_names = None
    counts = {}
    for stem, (img_subdir, split_label) in SOURCE_SPLITS.items():
        coco = json.loads((args.coco / "annotations" / f"instances_{stem}2017.json").read_text())
        class_names = class_names or _class_names(coco, args.harmonize_names)
        split_samples = _samples_for_split(coco, args.coco / img_subdir, split_label, class_names, args.harmonize_names)
        if split_label == SplitName.TEST:
            if args.test_gt_out:  # keep the private GT BEFORE hiding
                shutil.copy2(args.coco / "annotations" / "instances_test2017.json", args.test_gt_out)
            if args.hide_test:
                for s in split_samples:
                    s.bboxes = []  # hide test labels in the shared/written dataset
        counts[str(split_label)] = len(split_samples)
        samples.extend(split_samples)

    assert class_names is not None
    task = TaskInfo.from_class_names(primitive=Bbox, class_names=class_names, name=TASK_NAME)
    ds = HafniaDataset.from_samples_list(samples, DatasetInfo(dataset_name=args.name, tasks=[task]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ds.write(args.out)

    print(f"classes ({len(class_names)}): {class_names}")
    print(f"splits: {counts}")
    print(f"wrote native dataset -> {args.out}"
          + (f" | private test GT -> {args.test_gt_out}" if args.test_gt_out else "")
          + ("  [TEST LABELS HIDDEN]" if args.hide_test else "  [test labeled]"))


if __name__ == "__main__":
    main()
