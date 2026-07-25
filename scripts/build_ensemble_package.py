"""Build the slim eval-only Hafnia package for the DRAFE ensemble.

The package bundles one checkpoint per constituent — the anchor first, then every support detector —
with no dataset and no venv. The fusion itself lives in scripts/ensemble_eval.py; this builder only
stages the checkpoints: it temporarily replaces pretrained_models/ with a slim deployment set,
refreshes the ensemble_eval launch schema, hands the staged tree to the Hafnia CLI, and ALWAYS
restores the original pretrained_models/ directory.

Each `--anchor` / `--support` value is `family:path[:alpha]`; `--support` repeats once per support
detector, or use `--drafe` for the paper's Tab. 2 configuration. The DRAFE `--models` spec is derived
from them and printed as a ready-to-paste launch setting.

Output is a local `.zip` (`hafnia trainer create-zip`). **Upload it through the Hafnia web UI's New
Experiment form** — this script deliberately does not push to the platform itself. It runs entirely
offline and needs no configured profile.

Usage from the trainer root:

    python scripts/build_ensemble_package.py --drafe

    # or an explicit constituent set
    python scripts/build_ensemble_package.py \
        --anchor  lwdetr:pretrained_models/lw-detr-xlarge-a.zip:0.42 \
        --support lwdetr:pretrained_models/lw-detr-xlarge-b.zip:0.32 \
        --support rfdetr:pretrained_models/rfdetr-base.zip:0.26
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRETRAINED = ROOT / "pretrained_models"
BACKUP = ROOT / "pretrained_models__training_backup"

FAMILIES = ("lwdetr", "rfdetr", "dfine", "yolo")
HAFNIA_UPLOAD_CAP = 2 * 1000**3  # the platform's 2 GB upload limit

# Paper Tab. 2: anchor first, then the support detectors, with their reliability coefficients.
# Exposed as --drafe so the standard configuration needs no shell variable to survive a new terminal.
DRAFE_CONFIG = (
    ("anchor", "lwdetr:pretrained_models/lw-detr-xlarge-a.zip:0.42"),
    ("support", "lwdetr:pretrained_models/lw-detr-xlarge-b.zip:0.32"),
    ("support", "rfdetr:pretrained_models/rfdetr-base.zip:0.26"),
)


def _parse_constituent(value: str, role: str) -> tuple[str, Path, float]:
    """'family:path[:alpha]' -> (family, resolved path, alpha). Alpha defaults to 1.0.

    Windows paths carry a drive colon ('D:\\...'), so split off the family from the left and the
    alpha from the right rather than splitting the whole string on ':'.
    """
    family, _, rest = value.partition(":")
    family = family.strip().lower()
    if family not in FAMILIES:
        raise SystemExit(f"{role}: unknown family '{family}'. Choose from {list(FAMILIES)}.")
    if not rest:
        raise SystemExit(f"{role}: expected 'family:path[:alpha]', got '{value}'.")

    alpha = 1.0
    head, sep, tail = rest.rpartition(":")
    if sep and re.fullmatch(r"\s*[-+]?\d*\.?\d+\s*", tail):  # signed, so a bad alpha is reported, not silently pathed
        alpha, rest = float(tail), head
    if alpha < 0.0:
        raise SystemExit(f"{role}: reliability coefficient alpha must be non-negative, got {alpha}.")

    path = Path(rest.strip())
    return family, (path if path.is_absolute() else ROOT / path).resolve(), alpha


def _source_after_backup(source: Path) -> Path:
    """Translate a source under pretrained_models/ after that directory is renamed to BACKUP."""
    try:
        relative = source.relative_to(PRETRAINED.resolve())
    except ValueError:
        return source
    return BACKUP / relative


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the slim DRAFE ensemble package (anchor + N support detectors)."
    )
    parser.add_argument(
        "--drafe",
        action="store_true",
        help="Shorthand for the paper's Tab. 2 configuration: "
             + " ".join(f"--{r} {s}" for r, s in DRAFE_CONFIG),
    )
    parser.add_argument(
        "--anchor",
        metavar="FAMILY:PATH[:ALPHA]",
        help="The anchor detector, e.g. lwdetr:pretrained_models/lw-detr-xlarge-a.zip:0.42. "
             "Required unless --drafe is given.",
    )
    parser.add_argument(
        "--support",
        action="append",
        metavar="FAMILY:PATH[:ALPHA]",
        help="A support detector; repeat once per support model. Required unless --drafe.",
    )
    parser.add_argument(
        "--out",
        default="VisionOps_DRAFE_Ensemble.zip",
        help="Output package name, written under the trainer root.",
    )
    parser.add_argument("--eval-split", default="validation",
                        help="Split the printed launch command evaluates on.")
    parser.add_argument("--save-predictions", action="store_true",
                        help="Add --save-predictions to the printed launch command (needed for a "
                             "submission artifact on the hidden test split).")
    parser.add_argument("--samples", type=int, default=None,
                        help="Add --samples N to the printed launch command — a cheap platform "
                             "smoke test that proves the mounted-dataset path without a full run.")
    args = parser.parse_args()

    if args.drafe:
        if args.anchor or args.support:
            raise SystemExit("--drafe already sets the constituents; drop --anchor/--support "
                             "(or drop --drafe to specify them yourself).")
        args.anchor = next(spec for role, spec in DRAFE_CONFIG if role == "anchor")
        args.support = [spec for role, spec in DRAFE_CONFIG if role == "support"]
    elif not (args.anchor and args.support):
        raise SystemExit("Give --anchor and at least one --support, or use --drafe for the "
                         "paper's three-detector configuration.")

    constituents = [_parse_constituent(args.anchor, "anchor")]
    constituents += [_parse_constituent(v, f"support{i}") for i, v in enumerate(args.support, 1)]

    # Stage under the checkpoint's own file name so the two LW-DETR XLarge constituents stay
    # distinct; fall back to a role-based name if two inputs share a basename.
    staged: list[str] = []
    for i, (family, source, _alpha) in enumerate(constituents):
        role = "anchor" if i == 0 else f"support{i}"
        if not source.exists():
            raise SystemExit(f"{role}: checkpoint not found: {source}")
        if not source.is_file():
            raise SystemExit(f"{role}: expected a checkpoint ZIP file, got: {source}")
        if source.suffix.lower() != ".zip":
            raise SystemExit(f"{role}: checkpoint must be a .zip file: {source}")
        name = source.name if source.name not in staged else f"{family}-{role}.zip"
        staged.append(name)

    total_bytes = sum(source.stat().st_size for _f, source, _a in constituents)
    if total_bytes > HAFNIA_UPLOAD_CAP:
        print(
            f"WARNING: the {len(constituents)} checkpoints total {total_bytes / 1e9:.2f} GB, over "
            f"Hafnia's {HAFNIA_UPLOAD_CAP / 1e9:.0f} GB upload cap. Zipping will not help — the .pth "
            "payloads are already deflated. Strip each checkpoint to its inference weights "
            "(drop optimizer / lr_scheduler / ema / epoch / args) before uploading.\n"
        )

    ensemble_eval = ROOT / "scripts" / "ensemble_eval.py"
    if not ensemble_eval.is_file():
        raise SystemExit(f"Missing required evaluator: {ensemble_eval}")
    evaluator_text = ensemble_eval.read_text(encoding="utf-8")
    if "def _anchor_fusion(" not in evaluator_text:
        raise SystemExit(
            "scripts/ensemble_eval.py does not appear to contain the DRAFE fusion. "
            "Install the updated ensemble_eval.py before building the package."
        )
    if "unique_conf_scales" not in evaluator_text:
        raise SystemExit(
            "scripts/ensemble_eval.py still carries the two-model fusion (no per-support-detector "
            "unused sets). Update it before packaging a three-detector ensemble."
        )

    if BACKUP.exists():
        raise SystemExit(
            f"Backup directory already exists ({BACKUP}). A previous build may have failed. "
            "Restore pretrained_models/ from it before retrying."
        )

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    pretrained_existed = PRETRAINED.exists()

    try:
        if pretrained_existed:
            PRETRAINED.rename(BACKUP)
        PRETRAINED.mkdir(parents=True, exist_ok=False)

        for i, ((family, source, alpha), name) in enumerate(zip(constituents, staged)):
            role = "anchor" if i == 0 else f"support{i}"
            resolved = _source_after_backup(source) if pretrained_existed else source
            if not resolved.exists():
                raise SystemExit(f"{role}: source disappeared after staging backup: {resolved}")
            shutil.copy2(resolved, PRETRAINED / name)
            print(f"  staged {role} ({family}): {resolved.name} -> "
                  f"pretrained_models/{name} (alpha={alpha:.2f})")

        # Refresh the Hafnia launch schema using the updated ensemble evaluator.
        schema_result = subprocess.run(
            [sys.executable, "scripts/ensemble_eval.py", "--help"],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if schema_result.returncode != 0:
            raise SystemExit(
                "Could not refresh the ensemble_eval launch schema.\n"
                + schema_result.stderr.strip()
            )

        hafnia = ROOT / ".venv" / ("Scripts/hafnia.exe" if os.name == "nt" else "bin/hafnia")
        if not hafnia.is_file():
            raise SystemExit(f"Hafnia executable not found: {hafnia}")

        # The DRAFE --models spec, written against the STAGED names (what the package will contain).
        model_spec = ",".join(
            f"{family}:{name}:{alpha:g}"
            for (family, _src, alpha), name in zip(constituents, staged)
        )
        alpha_sum = sum(alpha for _f, _s, alpha in constituents)
        if abs(alpha_sum - 1.0) > 1e-6:
            print(f"\nWARNING: reliability coefficients sum to {alpha_sum:.4f}, not 1.0. "
                  "The paper's configuration is (0.42, 0.32, 0.26).\n")

        launch_cmd = (
            f'python scripts/ensemble_eval.py --models "{model_spec}" '
            f"--eval-split {args.eval_split}"
            + (f" --samples {args.samples}" if args.samples else "")
            + (" --save-predictions" if args.save_predictions else "")
        )

        build_result = subprocess.run(
            [str(hafnia), "trainer", "create-zip", "."],
            cwd=ROOT, env=env, check=False,
        )
        produced = ROOT / "trainer.zip"
        output = Path(args.out)
        output = output if output.is_absolute() else ROOT / output
        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        # Some Hafnia versions may return a nonzero code after producing a valid ZIP.
        if not produced.is_file():
            raise SystemExit(
                f"trainer.zip was not produced. Hafnia exited with code {build_result.returncode}."
            )
        output.unlink(missing_ok=True)
        produced.replace(output)

        print()
        print(f"Built: {output} ({output.stat().st_size / 1e6:.0f} MB)")
        print("\nUpload it on the Hafnia web UI's New Experiment form, then set:")
        print(f"\n  Command:  {launch_cmd}")
        print("\nOr fill the individual fields:")
        print(f"  models = {model_spec}")
        print(f"  eval_split = {args.eval_split}")
        print("  iou = 0.55")
        print("  threshold = 0.0")
        print("  skip_thr = 0.0")
        print("  unique_conf_scale = 0.97")
        print("  agreement_bonus = 0.03")
        print("  max_boxes_per_image = 300")
        print("  add_unique_support_boxes = true")
        if args.samples:
            print(f"  samples = {args.samples}   (smoke test — scores are NOT comparable)")
        if build_result.returncode != 0:
            print(
                f"\nWARNING: Hafnia exited with code {build_result.returncode}, but trainer.zip "
                "was produced and preserved as the requested output package."
            )
    finally:
        if PRETRAINED.exists():
            shutil.rmtree(PRETRAINED)
        if BACKUP.exists():
            BACKUP.rename(PRETRAINED)
            print("Restored original pretrained_models/ directory.")
        elif not pretrained_existed:
            print("Removed temporary pretrained_models/ staging directory.")


if __name__ == "__main__":
    main()
