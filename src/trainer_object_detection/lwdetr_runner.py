"""LW-DETR training, via the vendored `third_party/LW-DETR` + `trainer_lwdetr` adapter.

Mirrors the standalone trainer-lwdetr `scripts/train.py`: export the dataset to roboflow COCO,
bridge LW-DETR's COCO builder to it, run LW-DETR `main.main(args)` in-process, repackage
checkpoints, then benchmark the chosen checkpoint on the test split via the Hafnia WrappedModel
flow. Unlike D-FINE/YOLO, LW-DETR reuses the heavy Hafnia `metric_calculations` path.

Needs the pretrained archive (`pretrained_models/LWDETRMedium.zip`, ~296 MB) present — copy it from
the sibling trainer-lwdetr or point `model_path` at it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Type

import polars as pl
from hafnia.dataset.benchmark.benchmark import metric_calculations, run_inference_on_dataset
from hafnia.dataset.dataset_names import SplitName
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.dataset.hafnia_dataset_types import TaskInfo
from hafnia.dataset.primitives import Primitive
from hafnia.experiment import HafniaLogger
from hafnia.log import user_logger

DEFAULT_LWDETR_WEIGHTS = Path("pretrained_models/LWDETRMedium.zip")
DEFAULT_INFERENCE_MODEL = "checkpoint_best_ema"


def _remove_images_with_no_bboxes(dataset: HafniaDataset, model_primitive: Type[Primitive]) -> HafniaDataset:
    col = model_primitive.column_name()
    return dataset.update_samples(dataset.samples.filter(pl.col(col).list.len() > 0))


def _task_from_primitive(dataset: HafniaDataset, model_primitive: Type[Primitive]) -> TaskInfo:
    tasks = dataset.info.get_tasks_by_primitive(model_primitive)
    if len(tasks) == 1:
        return tasks[0]
    raise ValueError(f"Expected exactly one '{model_primitive.__name__}' task; found {len(tasks)}.")


def run_lwdetr(
    dataset: HafniaDataset,
    logger: HafniaLogger,
    output_dir: Path,
    epochs: int = 50,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
    model_path: Path = DEFAULT_LWDETR_WEIGHTS,
    inference_model_name: str = DEFAULT_INFERENCE_MODEL,
    resume: Optional[str] = None,  # checkpoint.pth to continue from (optimizer+LR+epoch); local-only
) -> Optional[dict]:
    # Vendored adapter + LW-DETR source.
    from trainer_lwdetr import lwdetr_config, utils
    from trainer_lwdetr.wrapped_model import InferenceConfig, InitModelConfig, WrappedModel, checkpoint_num_classes

    from trainer_object_detection import gpu_utils

    # Multi-GPU: launch under `torchrun --nproc_per_node=N` and LW-DETR's main() reads RANK/
    # WORLD_SIZE/LOCAL_RANK to init torch.distributed (true DDP). Plain `python` -> single GPU.
    gpu_utils.log_gpu_topology(user_logger.info)

    lwdetr_config.ensure_lwdetr_on_path()
    lwdetr_config.install_dataset_bridge()  # point LW-DETR's COCO builder at the roboflow layout
    utils.patch_lwdetr_for_hafnia_tracking()
    import main as lwdetr_main  # type: ignore  # vendored LW-DETR entrypoint

    # compile=False: torch.compile's inductor backend needs Triton, which is unavailable on Windows
    # (crashes on the first forward). The benchmark is a one-shot eval, so compilation isn't worth it.
    inference_config = InferenceConfig(compile=False)
    model_config = InitModelConfig.load_model(str(model_path), use_weights=True)
    model_primitive = model_config.task.primitive
    task_info = _task_from_primitive(dataset, model_primitive)
    num_classes = len(task_info.classes)

    dataset_test = dataset.create_split_dataset(split_name=SplitName.TEST)
    dataset_train_val = dataset.create_split_dataset(split_name=[SplitName.TRAIN, SplitName.VAL])
    dataset_train_val = _remove_images_with_no_bboxes(dataset_train_val, model_primitive)

    # Roboflow COCO export consumed by the bridged LW-DETR dataset builder. Under torchrun every
    # rank runs this function, so export once (rank 0) while the others wait — concurrent writers to
    # the same dir would corrupt it.
    dataset_path = Path(".data") / f"format_coco_lwdetr_{dataset_train_val.info.dataset_name}"
    gpu_utils.export_once(
        lambda: dataset_train_val.to_coco_format(dataset_path, task_name=task_info.name), dataset_path
    )

    path_experiment = Path(output_dir)
    path_experiment.mkdir(parents=True, exist_ok=True)
    # All LW-DETR variants share this output dir; the benchmark below globs `checkpoint*.pth/.zip`.
    # Clear any leftovers from a previous run/variant so we never repackage or load a checkpoint from
    # a DIFFERENT architecture (e.g. a stale hidden_dim=384 large ckpt into a 256-dim medium model).
    # When RESUMING we must keep `checkpoint.pth` (it is the resume source) — skip the cleanup; a
    # resume always continues the SAME variant, so there is no stale-arch risk.
    if not resume:
        for stale in list(path_experiment.glob("checkpoint*.pth")) + list(path_experiment.glob("checkpoint*.zip")):
            stale.unlink()

    # Reinit the classification head if the checkpoint's head size != dataset class count.
    pretrain_weights = model_config.model_weight_path
    pretrain_exclude_keys = None
    if pretrain_weights is not None:
        ckpt_classes = checkpoint_num_classes(pretrain_weights) or len(model_config.task.classes)
        if ckpt_classes != num_classes:
            user_logger.info(f"Reinitializing class head: checkpoint={ckpt_classes} vs dataset={num_classes}.")
            pretrain_exclude_keys = lwdetr_config.CLASS_HEAD_EXCLUDE_KEYS

    args = lwdetr_config.build_args(
        num_classes=num_classes,
        variant=model_config.name,  # build the arch matching the checkpoint's variant
        coco_path=dataset_path.as_posix(),
        output_dir=path_experiment.as_posix(),
        epochs=epochs,
        batch_size=batch_size,
        lr=learning_rate,
        # num_workers=0: avoid the DataLoader shared-memory IPC, which fails in Docker's small
        # default /dev/shm (64MB) with "unable to allocate shared memory". Robust for containers.
        num_workers=0,
        pretrain_weights=pretrain_weights,
        pretrain_exclude_keys=pretrain_exclude_keys,
        resume=resume,  # "" when not resuming; else LW-DETR restores full training state
    )
    lwdetr_main.main(args)  # train in-process (DDP across ranks under torchrun)

    # Past this point is checkpoint repackaging + single-GPU benchmark: main process only. Under
    # torchrun the non-zero ranks have finished their share of training and simply exit here.
    if not gpu_utils.is_main_process():
        return None

    # Repackage checkpoints as Hafnia model archives.
    archives: dict[str, Path] = {}
    for ckpt in sorted(path_experiment.glob("checkpoint*.pth")):
        cfg = InitModelConfig(name=model_config.name, task=task_info, model_weight_path=str(ckpt))
        archive = path_experiment / f"{ckpt.stem}.zip"
        cfg.save_model(archive)
        archives[ckpt.stem] = archive
    if not archives:
        user_logger.warning("LW-DETR produced no checkpoints; skipping benchmark.")
        return None

    # Benchmark on test if it has GT, else fall back to validation (matches dfine/yolo/rfdetr).
    def _has_gt(ds: HafniaDataset) -> bool:
        return ds.samples.select(pl.col(model_primitive.column_name()).list.len()).sum().item() > 0

    bench_dataset = dataset_test
    if not _has_gt(dataset_test):
        dataset_val = dataset.create_split_dataset(split_name=SplitName.VAL)
        if _has_gt(dataset_val):
            user_logger.info("No ground-truth annotations in the test set; benchmarking on 'validation' instead.")
            bench_dataset = dataset_val
        else:
            user_logger.warning("Neither test nor validation has ground truth; skipping benchmark.")
            return None

    benchmark_archive = archives.get(inference_model_name) or next(iter(archives.values()))
    model = WrappedModel.load_model(benchmark_archive, inference_config=inference_config)
    model.optimize_for_inference()
    predictions = run_inference_on_dataset(dataset=bench_dataset, model=model)
    # An undertrained/low-confidence model can predict zero boxes; metric_calculations then raises
    # "No predictions found". Skip scoring gracefully in that case so the run still completes and the
    # test-prediction artifact is written (matches the dfine/yolo "no split to score" handling).
    try:
        metrics = metric_calculations(prediction_dataset=predictions)
    except ValueError as exc:
        user_logger.warning(f"Skipping LW-DETR benchmark ({exc}).")
        return None
    for name, value in metrics.items():
        logger.log_metric(name, value, step=0)
    user_logger.info(f"LW-DETR benchmark metrics: {metrics}")
    return metrics
