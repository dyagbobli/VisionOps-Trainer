"""CLI to fine-tune D-FINE. Thin wrapper over `trainer_object_detection.dfine_train`.

    # smoke test (a few steps, confirms loss drops, no save/eval):
    python scripts/train_dfine.py --max-steps 20

    # real run:
    python scripts/train_dfine.py --epochs 10 --batch-size 4 --lr 1e-4
"""

import argparse
from pathlib import Path

from trainer_object_detection.dfine_train import train


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune D-FINE on the prepared dataset.")
    ap.add_argument("--prepared-dir", type=Path, default=Path(".data/prepared/dfine"))
    ap.add_argument("--output-dir", type=Path, default=Path(".data/experiments/dfine"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-steps", type=int, default=-1, help=">0 runs a quick smoke test")
    args = ap.parse_args()

    train(
        prepared_dir=args.prepared_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
