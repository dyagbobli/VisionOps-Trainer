"""Resume a locally interrupted training run — resolve which checkpoint to continue from.

Colab/HPC jobs get preempted or hit a session cap mid-run. Every family's underlying trainer already
writes a full-state checkpoint (optimizer + LR schedule + epoch), so training can be *continued*
rather than restarted:

    LW-DETR : ``checkpoint.pth``          (main.py --resume)        -> full state, per epoch
    RF-DETR : ``last.ckpt``               (PyTorch Lightning ckpt_path) -> full state, per epoch
    D-FINE  : ``checkpoint-<step>/``      (HF Trainer resume_from_checkpoint)
    YOLO    : ``weights/last.pt``         (Ultralytics resume=True)

This module maps a user request (``--resume`` auto, or ``--resume-from <path>`` explicit) to the
concrete checkpoint path for the selected family. It does NOT resume itself — each runner passes the
returned path to its backend.

Resume is a **local** convenience (Colab / PC / HPC). It is a no-op on the Hafnia platform: each
cloud job starts from a clean container with no prior local checkpoint, so ``resolve_resume`` returns
``None`` there even if asked, after warning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from hafnia import utils as hafnia_utils
from hafnia.log import user_logger

EXPERIMENTS_ROOT = Path(".data/experiments")


def _latest_by_mtime(paths) -> Optional[Path]:
    existing = [p for p in paths if p.exists()]
    if not existing:
        return None
    return max(existing, key=lambda p: p.stat().st_mtime)


def _auto_detect(model: str, experiments_root: Path) -> Optional[Path]:
    """Newest resumable checkpoint for ``model`` under ``experiments_root``, or None if there is none.

    dfine/yolo/lwdetr write to a FIXED ``<root>/<model>/`` dir (so re-running finds the same run);
    rfdetr writes to a per-run TIMESTAMPED dir, so we search all of them for the newest ckpt.
    """
    if not experiments_root.exists():
        return None
    if model == "lwdetr":
        return _latest_by_mtime(experiments_root.glob("**/checkpoint.pth"))
    if model == "rfdetr":
        return _latest_by_mtime(experiments_root.glob("**/last.ckpt")) or _latest_by_mtime(
            experiments_root.glob("**/*.ckpt")
        )
    if model == "yolo":
        return _latest_by_mtime(experiments_root.glob("**/weights/last.pt"))
    if model == "dfine":
        # HF Trainer resumes from a `checkpoint-<step>/` DIRECTORY; pick the newest one.
        ckpt_dirs = [p for p in experiments_root.glob("**/checkpoint-*") if p.is_dir()]
        return _latest_by_mtime(ckpt_dirs)
    raise ValueError(f"Unknown model family for resume: {model!r}")


def resolve_resume(
    model: str,
    resume: bool = False,
    resume_from: Optional[str] = None,
    experiments_root: Path = EXPERIMENTS_ROOT,
) -> Optional[str]:
    """Return the checkpoint path to resume ``model`` from, or None to start fresh.

    ``resume_from`` (an explicit path) wins over ``resume`` (auto-detect the newest checkpoint).
    Resume is skipped entirely on the Hafnia platform (see module docstring).
    """
    if not resume and not resume_from:
        return None

    if hafnia_utils.is_hafnia_cloud_job():
        user_logger.warning("Resume was requested but is not supported on the Hafnia platform; starting fresh.")
        return None

    if resume_from:
        path = Path(resume_from)
        if not path.exists():
            raise SystemExit(f"--resume-from '{resume_from}' does not exist.")
        user_logger.info(f"Resuming '{model}' from checkpoint: {path}")
        return str(path)

    found = _auto_detect(model, experiments_root)
    if found is None:
        user_logger.info(f"--resume: no prior '{model}' checkpoint found under {experiments_root}; starting fresh.")
        return None
    user_logger.info(f"--resume: continuing '{model}' from newest checkpoint {found}")
    return str(found)
