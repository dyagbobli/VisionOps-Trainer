"""CLI to evaluate a trained D-FINE model (COCO mAP). Wraps `dfine_eval.evaluate`.

    python scripts/eval_dfine.py --split test
"""

import argparse
from pathlib import Path

from trainer_object_detection.dfine_eval import evaluate


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a trained D-FINE model (COCO mAP).")
    ap.add_argument("--model-dir", type=Path, default=Path(".data/experiments/dfine"))
    ap.add_argument("--prepared-dir", type=Path, default=Path(".data/prepared/dfine"))
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    evaluate(args.model_dir, args.prepared_dir, args.split, args.batch_size)


if __name__ == "__main__":
    main()
