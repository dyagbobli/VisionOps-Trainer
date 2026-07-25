"""YOLO11/26 training via Ultralytics, fed by our `export_for_family(ds, "yolo")` output.

Our data_prep already writes the Ultralytics layout (images/{split}, labels/{split}, data.yaml),
so this just points `YOLO().train()` at that data.yaml and reads back mAP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from trainer_object_detection import gpu_utils


def run_yolo(
    prepared_dir: Path,
    output_dir: Path,
    epochs: int = 10,
    batch_size: int = 4,
    learning_rate: float = 0.01,
    weights: str = "pretrained_models/yolo26l.pt",  # local copy; swap for yolo26x.pt
    imgsz: int = 640,
    val_split: str = "test",  # split to benchmark on (caller picks one with ground truth)
    resume: Optional[str] = None,  # path to weights/last.pt to continue from; local-only
) -> dict:
    from ultralytics import YOLO, settings

    # Disable auto-detected 3rd-party loggers (clearml/comet/mlflow/wandb/...) so the packaged
    # trainer is deterministic and never tries to connect to external services.
    settings.update({k: False for k in ("clearml", "comet", "dvc", "hub", "mlflow", "neptune",
                                         "raytune", "tensorboard", "wandb") if k in settings})

    # Multi-GPU: hand Ultralytics the full device list ([0,1,..]) when several GPUs are visible in
    # one process — it spawns its own DDP. Under torchrun it's this rank's single GPU instead.
    gpu_utils.log_gpu_topology(print)
    device = gpu_utils.yolo_device()
    # Validation runs on a single device regardless (a one-shot eval doesn't benefit from DDP, and
    # Ultralytics' val() expects a scalar device).
    val_device = device[0] if isinstance(device, list) else device
    data_yaml = str((Path(prepared_dir) / "data.yaml").resolve())

    if resume:
        # Ultralytics resumes optimizer+LR+epoch from the checkpoint's OWN saved args: load the
        # `last.pt` and pass resume=True — data/epochs/save_dir all come from the checkpoint, so we
        # must NOT re-pass them (they'd be ignored with a warning).
        model = YOLO(resume)
        model.train(resume=True)
    else:
        model = YOLO(weights)
        model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            lr0=learning_rate,
            device=device,
            project=str(Path(output_dir).resolve()),
            name="train",
            exist_ok=True,
            verbose=False,
            workers=0,  # avoid DataLoader shared-memory IPC (Docker /dev/shm is only 64MB)
            amp=False,  # skip Ultralytics' AMP self-check, which downloads yolo26n.pt from GitHub at
                        # runtime — fails on the offline Hafnia platform (curl timeout / return 28)
        )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"

    # Benchmark on the chosen split defined in data.yaml.
    metrics = YOLO(str(best)).val(
        data=data_yaml, split=val_split, imgsz=imgsz, device=val_device, verbose=False, workers=0
    )
    return {
        "map": float(metrics.box.map),       # mAP@[.5:.95]
        "map_50": float(metrics.box.map50),  # mAP@.50
        "best": best,
    }
