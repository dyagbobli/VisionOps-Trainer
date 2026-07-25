from pathlib import Path
from typing import Optional

import mlflow
from hafnia.experiment import HafniaLogger
from hafnia.log import user_logger

CLI_TOOL = "cyclopts"

CLASS_MAPPINGS = {
    "COCO2OnlyVehicle": {
        "bicycle": "Vehicle",
        "car": "Vehicle",
        "motorcycle": "Vehicle",
        "bus": "Vehicle",
        "truck": "Vehicle",
        # Ignore the remaining classes
    },
    "Midwest2OnlyVehicle": {
        "Vehicle*": "Vehicle",
        # Ignore the remaining classes
    },
}

# Indices into the 12-element COCO eval vector (test_stats["coco_eval_bbox"]) returned by
# LW-DETR's engine.evaluate (pycocotools order): AP@[.5:.95], AP@.5, AP@.75, AP_s, AP_m, AP_l,
# AR@1, AR@10, AR@100, AR_s, AR_m, AR_l.
_COCO_AP_50_95 = 0
_COCO_AP_50 = 1
_COCO_AR_100 = 8


def patch_lwdetr_for_hafnia_tracking() -> None:
    """Log LW-DETR training/validation metrics to MLflow (Hafnia experiment tracker).

    LW-DETR has no callback hook - it writes metrics to ``log.txt``. ``main.main`` binds
    ``train_one_epoch`` and ``evaluate`` by name (``from engine import ...``), so we wrap those names
    *in the main module namespace* to capture the stats dicts they return and forward them to MLflow.

    ``evaluate`` carries no epoch and is called once for the regular model and (when ``--use_ema``)
    once more for the EMA model each epoch, so we track the epoch via ``train_one_epoch`` and use a
    per-epoch counter to distinguish the regular vs. EMA evaluation.
    """
    import main as lwdetr_main  # type: ignore  # vendored LW-DETR entrypoint (on sys.path)

    if getattr(lwdetr_main, "_hafnia_tracking_installed", False):
        return

    # Neutralize the pre-training speed benchmark (util.benchmark.benchmark). It hardcodes
    # `.cuda()` / `torch.cuda.synchronize()` and JIT-traces the model, which crashes on CPU and is
    # purely informational. `main` calls it via the module-global name `benchmark`.
    lwdetr_main.benchmark = lambda *args, **kwargs: {}

    original_train_one_epoch = lwdetr_main.train_one_epoch
    original_evaluate = lwdetr_main.evaluate
    state = {"epoch": 0, "eval_calls_this_epoch": 0}

    def _log(name: str, value, step: int) -> None:
        try:
            mlflow.log_metric(name, float(value), step=step)
        except Exception as exc:  # never let metric logging break training
            user_logger.warning(f"Failed to log metric '{name}': {exc}")

    def train_one_epoch_wrapper(*args, **kwargs):
        # Signature: (model, criterion, data_loader, optimizer, device, epoch, ...)
        epoch = kwargs.get("epoch", args[5] if len(args) > 5 else state["epoch"])
        state["epoch"] = epoch
        state["eval_calls_this_epoch"] = 0
        train_stats = original_train_one_epoch(*args, **kwargs)
        if "loss" in train_stats:
            _log("Loss/Train", train_stats["loss"], step=epoch)
        if "class_error" in train_stats:
            _log("Metrics/Train/ClassError", train_stats["class_error"], step=epoch)
        return train_stats

    def evaluate_wrapper(*args, **kwargs):
        test_stats, coco_evaluator = original_evaluate(*args, **kwargs)
        epoch = state["epoch"]
        is_ema = state["eval_calls_this_epoch"] >= 1
        state["eval_calls_this_epoch"] += 1
        group = "EMA" if is_ema else "Base"

        if "loss" in test_stats:
            _log(f"Loss/Test/{group}", test_stats["loss"], step=epoch)
        coco_eval = test_stats.get("coco_eval_bbox")
        if coco_eval is not None and len(coco_eval) >= 9:
            _log(f"Metrics/{group}/AP50_90", coco_eval[_COCO_AP_50_95], step=epoch)
            _log(f"Metrics/{group}/AP50", coco_eval[_COCO_AP_50], step=epoch)
            _log(f"Metrics/{group}/AR50_90", coco_eval[_COCO_AR_100], step=epoch)
        return test_stats, coco_evaluator

    lwdetr_main.train_one_epoch = train_one_epoch_wrapper
    lwdetr_main.evaluate = evaluate_wrapper
    lwdetr_main._hafnia_tracking_installed = True


def get_checkpoint_if_available(logger: HafniaLogger) -> Optional[Path]:
    """Return the path to a user-selected checkpoint archive, or ``None`` if none is available.

    On the Hafnia platform a checkpoint selected for an experiment is placed in the checkpoints
    directory (see ``HafniaLogger.path_model_checkpoints``). A checkpoint is a single compressed
    model archive (see ``InitModelConfig.save_model``), so only ``*.zip`` files are considered.
    """
    checkpoints_folder_path = logger.path_model_checkpoints()

    msg_no_checkpoint = "No checkpoint was found. Using pretrained model."
    if not checkpoints_folder_path.exists():
        user_logger.info(msg_no_checkpoint)
        return None

    checkpoint_files = sorted(checkpoints_folder_path.glob("*.zip"))
    if len(checkpoint_files) == 0:
        user_logger.info(msg_no_checkpoint)
        return None

    if len(checkpoint_files) > 1:
        checkpoint_names = [f.name for f in checkpoint_files]
        user_logger.warning(
            f"Only one checkpoint is expected, but multiple were found: {checkpoint_names}. "
            f"Using '{checkpoint_files[0].name}'."
        )

    return checkpoint_files[0]
