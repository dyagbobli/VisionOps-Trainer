"""CLI for canonical data preparation. Thin wrapper over `trainer_object_detection.data_prep`.

Build ONE HafniaDataset from a chosen source, then export it for one (or all) model families.

    python scripts/prepare_data.py --source custom --family dfine
    python scripts/prepare_data.py --source eccv   --family all
    python scripts/prepare_data.py --source custom --family dfine --harmonize-names

    --source : custom | eccv | cloud
    --family : rfdetr | dfine | lwdetr | yolo | all | none   (none = build + verify only)
"""

import argparse

import polars as pl
from hafnia.dataset.hafnia_dataset import HafniaDataset

from trainer_object_detection.data_prep import FAMILY_TO_FORMAT, export_for_family, get_source_dataset


def verify(ds: HafniaDataset) -> None:
    print("=== canonical HafniaDataset ===")
    print("dataset_name:", ds.info.dataset_name)
    for t in ds.info.tasks:
        print(f"  task={t.name!r} primitive={t.primitive.__name__} n_classes={len(t.classes)}")
        print("  classes:", [c.name for c in t.classes])
    counts = {s: n for s, n in ds.samples.group_by("split").len().iter_rows()}
    print("split counts:", counts)
    print("total bboxes:", ds.samples.select(pl.col("bboxes").list.len().sum()).item())


def main() -> None:
    ap = argparse.ArgumentParser(description="Build canonical HafniaDataset and export for model families.")
    ap.add_argument("--source", choices=["custom", "eccv", "cloud"], default="custom")
    ap.add_argument("--family", choices=[*FAMILY_TO_FORMAT, "all", "none"], default="none",
                    help="Model family you're working on this session.")
    ap.add_argument("--harmonize-names", action="store_true",
                    help="Map custom class names to Hafnia convention (underscores -> spaces). "
                         "Only affects --source custom; use for benchmarking against Hafnia data.")
    args = ap.parse_args()

    print(f"source={args.source}  family={args.family}  harmonize_names={args.harmonize_names}")
    ds = get_source_dataset(args.source, harmonize_names=args.harmonize_names)
    verify(ds)

    if args.family == "none":
        print("\n(no export requested; pass --family rfdetr|dfine|lwdetr|yolo|all)")
        return
    families = list(FAMILY_TO_FORMAT) if args.family == "all" else [args.family]
    for fam in families:
        out = export_for_family(ds, fam)
        print(f"[{fam}] format={FAMILY_TO_FORMAT[fam]} -> {out}")


if __name__ == "__main__":
    main()
