"""Dispatch a training run for a non-RF-DETR model family (D-FINE today; LW-DETR/YOLO TODO).

Mirrors the dataset acquisition of the RF-DETR `scripts/train.py` (the hidden dataset on the
Hafnia platform, otherwise a local dataset) so the same entrypoint works locally, in
`hafnia runc launch-local`, and on the cloud. Flow: load HafniaDataset -> export for the family
-> train -> evaluate -> log metrics via HafniaLogger.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import polars as pl
from hafnia import utils as hafnia_utils
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.experiment import HafniaLogger
from hafnia.log import user_logger

from trainer_object_detection import gpu_utils
from trainer_object_detection.data_prep import export_for_family

PREPARED_ROOT = Path(".data/prepared")
EXPERIMENTS_ROOT = Path(".data/experiments")
LOCAL_DATASET_NAME = "eccv-cross-city"  # matches RF-DETR train.py local default


def _load_dataset(samples: Optional[int], dataset_path: Optional[str] = None) -> HafniaDataset:
    if hafnia_utils.is_hafnia_cloud_job():
        dataset = HafniaDataset.from_path(hafnia_utils.get_dataset_path_in_hafnia_cloud())
    elif dataset_path:  # local training on a native dataset dir (e.g. a custom build)
        dataset = HafniaDataset.from_path(Path(dataset_path))
    else:
        dataset = HafniaDataset.from_name(LOCAL_DATASET_NAME, version="1.0.0")
    if samples is not None:
        dataset = dataset.select_samples(n_samples=samples)
    return dataset


def _first_split_with_gt(prepared_dir: Path) -> Optional[str]:
    """Pick a split that has ground-truth boxes for benchmarking (test preferred, then val).

    States explicitly when the test set has no labels and the benchmark falls back to validation
    (e.g. a hidden-test dataset), so the log is unambiguous about which split was scored.
    """
    import json

    from trainer_object_detection.dfine_data import SPLIT_DIRS

    def _has_gt(split: str) -> bool:
        ann = prepared_dir / SPLIT_DIRS[split] / "_annotations.coco.json"
        if not ann.exists():
            return False
        coco = json.loads(ann.read_text())
        return any(a.get("bbox") and a["bbox"][0] is not None for a in coco["annotations"])

    if _has_gt("test"):
        return "test"
    if _has_gt("val"):
        user_logger.info("No ground-truth annotations in the test set; benchmarking on 'validation' instead.")
        return "val"
    return None


def _yolo_split_with_gt(prepared_dir: Path) -> str:
    """Pick a YOLO split that has label files with content (test preferred, then val).

    Logs the test->val fallback explicitly when the test set has no labels (hidden-test dataset).
    """
    test_labels = prepared_dir / "labels" / "test"
    if test_labels.exists() and any(p.stat().st_size > 0 for p in test_labels.glob("*.txt")):
        return "test"
    user_logger.info("No ground-truth annotations in the test set; benchmarking on 'validation' instead.")
    return "val"


def _store_model_in_logger(model: str, output_dir: Path, logger: HafniaLogger) -> None:
    """Copy the family's final model into ``logger.path_model()`` (the Hafnia TaaS artifact folder).

    dfine/yolo/lwdetr otherwise save only under ``.data/experiments/<family>/``, so without this the
    platform's TaaS framework finds no model in the expected folder (it prints HOW_TO_STORE_YOUR_MODEL
    .txt) and the trained model is lost. rfdetr already saves there via scripts/train.py.
    """
    import shutil

    model_dir = logger.path_model()
    model_dir.mkdir(parents=True, exist_ok=True)
    if model == "dfine":  # HuggingFace dir: copy the top-level model files (skip intermediate checkpoint-*/ dirs)
        for item in output_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, model_dir / item.name)
    elif model == "yolo":
        best = output_dir / "train" / "weights" / "best.pt"
        if best.exists():
            shutil.copy2(best, model_dir / "best.pt")
    elif model == "lwdetr":  # prefer the EMA/regular/total best archive, else any checkpoint archive
        for stem in ("checkpoint_best_ema", "checkpoint_best_regular", "checkpoint_best_total"):
            arch = output_dir / f"{stem}.zip"
            if arch.exists():
                shutil.copy2(arch, model_dir / arch.name)
                break
        else:
            zips = sorted(output_dir.glob("checkpoint*.zip"))
            if zips:
                shutil.copy2(zips[0], model_dir / zips[0].name)

    stored = [p.name for p in model_dir.iterdir() if p.name != "HOW_TO_STORE_YOUR_MODEL.txt"]
    if stored:
        user_logger.info(f"Stored model for TaaS in {model_dir}: {stored}")
    else:
        user_logger.warning(f"No '{model}' model artifact found to store in {model_dir}.")


def _emit_test_predictions(model: str, output_dir: Path, dataset: HafniaDataset, logger: HafniaLogger) -> None:
    """Write the trained model's TEST-split predictions in native Hafnia format (the AI-City
    submission artifact). Always runs (test GT not required). Best-effort: warns on failure."""
    from hafnia.dataset.dataset_names import SplitName
    from hafnia.dataset.primitives import Bbox

    from trainer_object_detection.test_predictions import build_inference_model, write_test_predictions

    if model == "dfine":
        ckpt = output_dir  # HF model directory
    elif model == "yolo":
        ckpt = output_dir / "train" / "weights" / "best.pt"
    else:  # lwdetr: the best repackaged archive
        ckpt = next((output_dir / f"{s}.zip" for s in ("checkpoint_best_ema", "checkpoint_best_regular",
                     "checkpoint_best_total") if (output_dir / f"{s}.zip").exists()), None)
    if ckpt is None or not Path(ckpt).exists():
        user_logger.warning(f"No checkpoint to predict with for '{model}'; skipping test predictions.")
        return
    try:
        task = dataset.info.get_tasks_by_primitive(Bbox)[0]
        dataset_test = dataset.create_split_dataset(split_name=SplitName.TEST)
        model_infer = build_inference_model(model, str(ckpt), task)
        write_test_predictions(model_infer, dataset_test, logger._path_artifacts())
    except Exception as exc:  # noqa: BLE001 - submission output is best-effort; don't fail the run
        user_logger.warning(f"Could not write test predictions for '{model}': {exc}")


def run_family(
    model: str,
    epochs: int = 10,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    samples: Optional[int] = None,
    project_name: str = "Trainer multi-model",
    weights: Optional[str] = None,  # pretrained-weights override; None -> each family's default
    dataset_path: Optional[str] = None,  # local native dataset dir; None -> eccv (or cloud on platform)
    resume: bool = False,  # auto-detect + continue this family's newest local checkpoint
    resume_from: Optional[str] = None,  # explicit checkpoint path (overrides --resume); local-only
    log_dir: Optional[str] = None,  # base dir for run data; None -> ./.data. Point at Drive to persist.
):
    if model not in ("dfine", "yolo", "lwdetr"):
        raise ValueError(f"Unknown model family: {model!r}")

    dataset = _load_dataset(samples, dataset_path)
    # All run data (checkpoints, metrics, predictions) goes under <log_dir>/experiments/<model>. Point
    # --log-dir at persistent storage (e.g. Drive) so a session drop doesn't lose the run.
    experiments_root = (Path(log_dir) / "experiments") if log_dir else EXPERIMENTS_ROOT
    output_dir = experiments_root / model

    # Resolve which checkpoint (if any) to continue from. No-op on Hafnia / when not requested.
    from trainer_object_detection.resume_utils import resolve_resume

    resume_ckpt = resolve_resume(model, resume=resume, resume_from=resume_from, experiments_root=experiments_root)

    logger = HafniaLogger(project_name=project_name, log_dir=log_dir or "./.data")
    logger.log_configuration(
        {
            "model": model,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "dataset": dataset.info.dataset_name,
            "n_images": dataset.samples.height,
        }
    )

    # LW-DETR owns its own roboflow export + heavy Hafnia benchmark; delegate entirely. Under
    # torchrun it trains with DDP across ranks and benchmarks on rank 0; the artifact copy /
    # submission write below must therefore also run on the main process only.
    if model == "lwdetr":
        from trainer_object_detection.lwdetr_runner import DEFAULT_LWDETR_WEIGHTS, run_lwdetr

        run_lwdetr(dataset, logger, output_dir, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
                   model_path=Path(weights) if weights else DEFAULT_LWDETR_WEIGHTS, resume=resume_ckpt)
        if not gpu_utils.is_main_process():
            return logger
        _store_model_in_logger("lwdetr", output_dir, logger)
        _emit_test_predictions("lwdetr", output_dir, dataset, logger)
        return logger

    # D-FINE / YOLO: lightweight export + runner. The dataset->family export happens once even under
    # torchrun (concurrent writers would corrupt the shared dir); the other ranks wait for it.
    prepared_dir = PREPARED_ROOT / model
    gpu_utils.export_once(lambda: export_for_family(dataset, model, PREPARED_ROOT), prepared_dir)

    if model == "dfine":
        # Train across ALL ranks (HF Trainer drives DDP); only the main process benchmarks + saves.
        _train_dfine(prepared_dir, output_dir, epochs, batch_size, learning_rate, checkpoint=weights,
                     resume=resume_ckpt)
        if not gpu_utils.is_main_process():
            return logger
        metrics = _benchmark_dfine(prepared_dir, output_dir)
    else:  # yolo — multi-GPU is in-process DDP (Ultralytics owns the fan-out from one process)
        from trainer_object_detection.yolo_runner import run_yolo

        val_split = _yolo_split_with_gt(prepared_dir)
        metrics = run_yolo(prepared_dir, output_dir, epochs, batch_size, learning_rate, val_split=val_split,
                           weights=weights or "pretrained_models/yolo26l.pt", resume=resume_ckpt)
        if not gpu_utils.is_main_process():
            return logger

    _store_model_in_logger(model, output_dir, logger)  # copy final model to the TaaS artifact folder
    _emit_test_predictions(model, output_dir, dataset, logger)  # AI-City submission predictions (test)

    if metrics is None:
        user_logger.warning("No split with ground-truth boxes found; skipping benchmark.")
        return logger

    for key in ("map", "map_50"):
        if key in metrics:
            logger.log_metric(key, float(metrics[key]), step=0)
    user_logger.info(f"Benchmark: mAP={metrics.get('map'):.4f} mAP50={metrics.get('map_50'):.4f}")
    return logger


def _train_dfine(prepared_dir: Path, output_dir: Path, epochs: int, batch_size: int, learning_rate: float,
                 checkpoint: Optional[str] = None, resume: Optional[str] = None):
    """Train D-FINE. Runs on every rank under torchrun (HF Trainer drives DDP itself)."""
    # Lazy imports: heavy deps (transformers) only when actually training D-FINE.
    from trainer_object_detection.dfine_data import DFINE_CHECKPOINT
    from trainer_object_detection.dfine_train import train

    train(prepared_dir=prepared_dir, output_dir=output_dir, epochs=epochs,
          batch_size=batch_size, learning_rate=learning_rate, checkpoint=checkpoint or DFINE_CHECKPOINT,
          resume=resume)


def _benchmark_dfine(prepared_dir: Path, output_dir: Path):
    """Benchmark the trained D-FINE model. Main-process only (single-GPU one-shot eval)."""
    from trainer_object_detection.dfine_eval import evaluate

    split = _first_split_with_gt(prepared_dir)
    if split is None:
        return None
    res = evaluate(model_dir=output_dir, prepared_dir=prepared_dir, split=split)
    return {"map": float(res["map"].item()), "map_50": float(res["map_50"].item())}
