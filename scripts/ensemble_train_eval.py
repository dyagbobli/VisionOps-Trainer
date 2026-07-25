"""Self-contained TRAIN+FUSE DRAFE entrypoint (for the Hafnia ensemble packages).

Unlike `ensemble_eval.py` (eval-only), this first fine-tunes EACH constituent for a few epochs on the
mounted dataset, then applies DRAFE fusion to the trained models — so the ensemble is compared on the
same footing as the single-model packages (all trained on Hafnia's data before predicting).

Flow (one Hafnia run):
  1. for each `family:weightfile:alpha` -> `train.py --model <family> --weights pretrained_models/<weightfile> --epochs N`
     then stage the trained checkpoint back into pretrained_models/ as `trained-<family>-<i>`.
  2. `ensemble_eval.py` over the TRAINED checkpoints on the labeled split -> logs the fused ensemble
     metric (your comparison number).
  3. if --save-predictions: a second fuse on the test split -> saves the fused test predictions
     (the scoreboard submission).

Both train.py and ensemble_eval.py auto-detect the Hafnia cloud dataset (mount) or take --dataset-path
locally, so the same command works on the platform and on your PC.

Usage (ANCHOR FIRST, then the support detectors — the paper's Tab. 2 configuration):
    python scripts/ensemble_train_eval.py \
        --models "lwdetr:lw-detr-xlarge-a.zip:0.42,lwdetr:lw-detr-xlarge-b.zip:0.32,rfdetr:rfdetr-base.zip:0.26" \
        --epochs 5 --save-predictions
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Optional

from cyclopts import App, Parameter
from hafnia.experiment.command_builder import auto_save_command_builder_schema
from hafnia.log import user_logger
from hafnia.utils import is_hafnia_cloud_job

from trainer_object_detection import utils

ROOT = Path(__file__).resolve().parent.parent
PRETRAINED = ROOT / "pretrained_models"
EXPERIMENTS = ROOT / ".data" / "experiments"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

app = App(name="ensemble_train_eval", help="Train the DRAFE constituents, then fuse them.")


def _parse_models(spec: str) -> list[tuple[str, str, str]]:
    """'family:weightfile:alpha,...' -> [(family, weightfile, alpha)]. Alpha defaults to '1'."""
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) < 2:
            raise SystemExit(f"Bad model spec '{item}'. Use family:weightfile[:weight].")
        family, wfile = parts[0], parts[1]
        weight = parts[2] if len(parts) > 2 else "1"
        out.append((family, wfile, weight))
    return out


def _model_output_dir() -> Optional[Path]:
    """Where train.py / run_family wrote the trained model archives — the SAME dir that
    HafniaLogger.path_model() resolves to. On Hafnia cloud that is $MDI_MODEL_DIR or /opt/ml/model;
    ONLY on a local run is it .data/experiments/<run>/model. The orchestrator previously assumed the
    local layout, so on the platform it never found the freshly-trained model ("No trained model
    found after training ...")."""
    if "MDI_MODEL_DIR" in os.environ:
        d = Path(os.environ["MDI_MODEL_DIR"])
        return d if d.is_dir() else None
    if is_hafnia_cloud_job():
        d = Path("/opt/ml/model")
        return d if d.is_dir() else None
    runs = sorted((p for p in EXPERIMENTS.glob("*") if (p / "model").is_dir()), key=lambda p: p.stat().st_mtime)
    return (runs[-1] / "model") if runs else None


def _clear_model_output_dir() -> None:
    """All constituents write to the SAME logger.path_model() (e.g. /opt/ml/model on cloud) with the
    SAME archive filenames. Clear it before each training so staging picks up ONLY the current
    family's checkpoints, never a stale archive left by the previous constituent."""
    d = _model_output_dir()
    if d is None or not d.exists():
        return
    for p in d.iterdir():
        if p.name == "HOW_TO_STORE_YOUR_MODEL.txt":
            continue
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                p.unlink()
            except OSError:
                pass


def _stage_trained(family: str, model_dir: Path, idx: int) -> str:
    """Copy the freshly-trained weight from a run's model/ dir into pretrained_models/ under a name
    ensemble_eval can consume; return that name."""
    if family == "dfine":  # HuggingFace directory
        name = f"trained-dfine-{idx}"
        dst = PRETRAINED / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(model_dir, dst)
    elif family == "yolo":
        name = f"trained-yolo-{idx}.pt"
        shutil.copy2(model_dir / "best.pt", PRETRAINED / name)
    else:  # rfdetr / lwdetr -> a Hafnia .zip (prefer EMA)
        src = next((model_dir / f"{s}.zip" for s in ("checkpoint_best_ema", "checkpoint_best_regular",
                    "checkpoint_best_total") if (model_dir / f"{s}.zip").exists()), None)
        if src is None:
            raise SystemExit(f"{family}: no checkpoint_best_*.zip in {model_dir}")
        name = f"trained-{family}-{idx}.zip"
        shutil.copy2(src, PRETRAINED / name)
    return name


def _run(cmd: list[str]) -> None:
    user_logger.info("  $ " + " ".join(str(c) for c in cmd))
    subprocess.run(cmd, cwd=str(ROOT), env=ENV, check=True)


@app.default
def main(
    models: Annotated[str, Parameter(help="'family:weightfile:alpha,...' — ANCHOR FIRST, then the "
                                          "support detectors (weightfile under pretrained_models/)")],
    epochs: Annotated[int, Parameter(help="Epochs to fine-tune EACH constituent")] = 5,
    batch_size: Annotated[int, Parameter(help="Per-GPU batch size")] = 4,
    learning_rate: Annotated[float, Parameter(help="Learning rate")] = 1e-4,
    eval_split: Annotated[str, Parameter(help="Labeled split to score the fused ensemble on")] = "validation",
    save_predictions: Annotated[bool, Parameter(help="Also fuse+save TEST predictions (scoreboard submission)")] = False,
    samples: Annotated[Optional[int], Parameter(help="Limit samples (smoke test)")] = None,
    dataset_path: Annotated[Optional[str], Parameter(help="Local dataset dir; omit on Hafnia (mounted)")] = None,
    project_name: Annotated[str, Parameter(help="Experiment/project name")] = "Anchor ensemble train+eval",
    iou: Annotated[float, Parameter(help="Fusion IoU threshold tau_f for same-class anchor/support matching")] = 0.55,
    threshold: Annotated[float, Parameter(help="Per-model inference threshold; 0 preserves maximum recall")] = 0.0,
    skip_thr: Annotated[float, Parameter(help="Optional pre-fusion score floor; 0 disables filtering")] = 0.0,
    unique_conf_scale: Annotated[float, Parameter(help="CHR confidence scale gamma_k for unmatched support boxes")] = 0.97,
    agreement_bonus: Annotated[float, Parameter(help="Agreement bonus lambda, applied per ADDITIONAL agreeing detector")] = 0.03,
    max_boxes_per_image: Annotated[int, Parameter(help="Final detection budget K per image")] = 300,
):
    """Fine-tune each constituent, then fuse them with DRAFE.

    The first model in --models is the anchor; every model after it is a support detector. The
    paper's configuration is LW-DETR XLarge-A (alpha=0.42) anchor, LW-DETR XLarge-B (0.32) and
    RF-DETR Base (0.26) support.
    """
    specs = _parse_models(models)
    if len(specs) < 2:
        raise SystemExit("DRAFE needs at least two models: the anchor first, then one or more "
                         "support detectors.")
    try:
        parsed_weights = [float(weight) for _family, _wfile, weight in specs]
    except ValueError as exc:
        raise SystemExit("Every reliability coefficient (alpha) must be numeric.") from exc
    if any(weight < 0.0 for weight in parsed_weights):
        raise SystemExit("Reliability coefficients must be non-negative.")
    if sum(parsed_weights) <= 0.0:
        raise SystemExit("At least one reliability coefficient must be greater than zero.")
    if abs(sum(parsed_weights) - 1.0) > 1e-6:
        user_logger.warning("Reliability coefficients do not sum to 1.0. The paper's configuration "
                            "is (0.42, 0.32, 0.26).")
    if max_boxes_per_image <= 0:
        raise SystemExit("--max-boxes-per-image must be greater than zero.")
    if iou < 0.0 or iou > 1.0:
        raise SystemExit("--iou must be between 0 and 1.")
    if threshold < 0.0 or skip_thr < 0.0 or unique_conf_scale < 0.0 or agreement_bonus < 0.0:
        raise SystemExit("Thresholds, scale, and agreement bonus must be non-negative.")

    roles = ", ".join(
        f"{'anchor' if i == 0 else f'support{i}'}={family}:{wfile} (alpha={parsed_weights[i]:.3f})"
        for i, (family, wfile, _w) in enumerate(specs)
    )
    user_logger.info(
        f"DRAFE configuration: {roles}, tau_f={iou:.3f}, gamma={unique_conf_scale:.3f}, "
        f"lambda={agreement_bonus:.3f} per additional agreeing detector, K={max_boxes_per_image}."
    )

    # 1) train each constituent, stage the trained checkpoint.
    trained: list[str] = []
    staged_names: list[str] = []
    try:
        for idx, (family, wfile, weight) in enumerate(specs):
            cmd = [sys.executable, "scripts/train.py", "--model", family,
                   "--weights", f"pretrained_models/{wfile}", "--epochs", str(epochs),
                   "--batch-size", str(batch_size), "--learning-rate", str(learning_rate),
                   "--project-name", f"{project_name} [{family}]"]
            if samples is not None:
                cmd += ["--samples", str(samples)]
            if dataset_path:
                cmd += ["--dataset-path", dataset_path]
            user_logger.info(f"=== training constituent {idx + 1}/{len(specs)}: {family} ({wfile}) ===")
            _clear_model_output_dir()  # avoid staging a stale archive from the previous constituent
            _run(cmd)
            model_dir = _model_output_dir()
            if model_dir is None:
                raise SystemExit(f"No trained model found after training {family}.")
            nm = _stage_trained(family, model_dir, idx)
            staged_names.append(nm)
            trained.append(f"{family}:{nm}:{weight}")

        # 2) fuse the TRAINED models on the labeled split -> logs the ensemble metric.
        def _fuse(split: str, save: bool):
            cmd = [
                sys.executable,
                "scripts/ensemble_eval.py",
                "--models",
                ",".join(trained),
                "--eval-split",
                split,
                "--project-name",
                project_name,
                "--iou",
                str(iou),
                "--threshold",
                str(threshold),
                "--skip-thr",
                str(skip_thr),
                "--unique-conf-scale",
                str(unique_conf_scale),
                "--agreement-bonus",
                str(agreement_bonus),
                "--max-boxes-per-image",
                str(max_boxes_per_image),
            ]
            if samples is not None:  # smoke test: limit the FUSED eval too, not just training
                cmd += ["--samples", str(samples)]
            if save:
                cmd += ["--save-predictions"]
            if dataset_path:
                cmd += ["--dataset-path", dataset_path]
            _run(cmd)

        user_logger.info(f"=== DRAFE-fusing {len(trained)} trained models on '{eval_split}' (metric) ===")
        _fuse(eval_split, save=False)
        if save_predictions:
            user_logger.info("=== DRAFE-fusing on 'test' + saving predictions (submission) ===")
            _fuse("test", save=True)
    finally:
        # Don't leave the staged trained-* weights behind (they live in pretrained_models/).
        for nm in staged_names:
            p = PRETRAINED / nm
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink()


if __name__ == "__main__":
    from trainer_object_detection import gpu_utils

    if gpu_utils.is_main_process():
        path = auto_save_command_builder_schema(main, cli_tool=utils.CLI_TOOL, order=2)
        user_logger.info(f"Launch schema saved to: {path}")
    app()
