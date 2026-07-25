"""Multi-GPU helpers shared by every family runner.

Two ways a run can see more than one GPU, and this module makes both work:

* **In-process** (plain ``python scripts/train.py``): one process sees all visible GPUs.
  YOLO is handed the full device list (Ultralytics spawns its own DDP); D-FINE's HF
  ``Trainer`` wraps the model in ``DataParallel`` automatically. This is what the Hafnia
  platform uses, so it needs no launch-command change.

* **torchrun DDP** (``torchrun --nproc_per_node=N scripts/train.py ...`` on HPC): one
  process *per* GPU, each with ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK`` set. RF-DETR and
  LW-DETR read these env vars and init ``torch.distributed`` themselves, giving true DDP.
  Under torchrun every rank runs the whole script, so shared one-time work (the COCO export)
  must be guarded to a single rank — that's what ``export_once`` is for.

Detection is env-based (``LOCAL_RANK``/``WORLD_SIZE``) so it holds before the underlying
library has initialized its process group.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Union

import torch


def device_count() -> int:
    """Number of visible CUDA GPUs (0 on CPU-only hosts)."""
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def is_torchrun() -> bool:
    """True when launched under ``torchrun`` / ``torch.distributed`` (one process per GPU)."""
    return "LOCAL_RANK" in os.environ or int(os.environ.get("WORLD_SIZE", "1")) > 1


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def global_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main_process() -> bool:
    """True only on global rank 0 (or any non-distributed run)."""
    return global_rank() == 0


def yolo_device() -> Union[str, int, list[int]]:
    """Device argument for Ultralytics ``YOLO.train``.

    - CPU host -> ``"cpu"``
    - under torchrun -> this rank's single GPU (``LOCAL_RANK``); torchrun owns the fan-out
    - single GPU -> ``0``
    - several GPUs in one process -> ``[0, 1, ...]`` so Ultralytics spawns in-process DDP
    """
    n = device_count()
    if n <= 0:
        return "cpu"
    if is_torchrun():
        return local_rank()
    return list(range(n)) if n > 1 else 0


def log_gpu_topology(emit: Callable[[str], None]) -> None:
    """Print how many GPUs are visible and which multi-GPU mode is in effect."""
    n = device_count()
    if n == 0:
        emit("CUDA not available. Training on CPU.")
        return
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    if is_torchrun():
        mode = f"torchrun DDP (world_size={world_size()}, this rank={global_rank()} -> cuda:{local_rank()})"
    elif n > 1:
        mode = "in-process multi-GPU (DataParallel / library DDP)"
    else:
        mode = "single GPU"
    emit(f"CUDA available. GPUs visible: {n} {names} | mode: {mode}")


def export_once(export_fn: Callable[[], None], export_dir: Path, timeout: float = 3600.0) -> None:
    """Run ``export_fn`` exactly once across ranks, with the other ranks waiting for it.

    Under torchrun every rank executes the script, but the dataset->COCO export must happen
    once (concurrent writers would corrupt the shared dir). Global rank 0 does the export and
    drops a completion marker; the rest poll for it. The marker is keyed by the torchrun run id
    (``TORCHELASTIC_RUN_ID``) so a stale marker from a previous run is never mistaken for this
    run's. Outside torchrun this is just a direct call.
    """
    if not is_torchrun():
        export_fn()
        return

    run_id = os.environ.get("TORCHELASTIC_RUN_ID", "local")
    marker = Path(export_dir) / f".export_complete_{run_id}"
    if is_main_process():
        export_fn()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("ok")
        return

    waited = 0.0
    while not marker.exists():
        time.sleep(2.0)
        waited += 2.0
        if waited > timeout:
            raise TimeoutError(
                f"Rank {global_rank()} waited {timeout:.0f}s for the dataset export marker {marker} "
                "but it never appeared (rank 0 export may have failed)."
            )
