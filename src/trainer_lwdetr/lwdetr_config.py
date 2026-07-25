"""Adapter glue between the Hafnia trainer package and the vendored LW-DETR source.

LW-DETR (``third_party/LW-DETR``) has no pip package and no Python API - it is driven by
``torchrun main.py <many args>`` plus shell scripts. This module bridges that gap:

* :func:`ensure_lwdetr_on_path` puts the vendored LW-DETR root on ``sys.path`` so its top-level
  modules (``main``, ``engine``, ``models``, ``datasets``, ``util``) become importable.
* :data:`DEFAULT_ARGS` mirrors ``scripts/lwdetr_medium_coco_train.sh`` exactly so the architecture
  matches the official ``LWDETR_medium`` checkpoints (the default variant).
* :func:`build_args` produces the ``argparse.Namespace`` that ``main.main`` / ``models.build_model``
  expect, overlaying the chosen variant's config plus per-run values (epochs, batch size, ...).
* :func:`install_dataset_bridge` points LW-DETR's COCO dataset builder at the *roboflow* layout that
  ``HafniaDataset.to_coco_format`` writes (``train/``, ``valid/``, ``test/`` each with
  ``_annotations.coco.json``) instead of the upstream ``train2017/val2017`` layout.
* :data:`CLASS_HEAD_EXCLUDE_KEYS` lists the classification-head weights to drop when fine-tuning a
  checkpoint onto a dataset with a different number of classes (auto class-head reinit).
"""

import os
import sys
from pathlib import Path
from typing import List, Optional

# LW-DETR variants. Each entry mirrors the matching scripts/lwdetr_<variant>_coco_train.sh so the
# built architecture matches the official LWDETR_<variant> checkpoints. _COMMON_ARGS holds the args
# shared by every variant; VARIANTS holds only the per-variant deltas (encoder size + decoder width).
_COMMON_ARGS = {
    # optimization (shared)
    "lr": 1e-4,
    "lr_encoder": 1.5e-4,
    "weight_decay": 1e-4,
    # backbone / encoder (shared)
    "vit_encoder_num_layers": 10,
    "window_block_indexes": [0, 1, 3, 6, 7, 9],
    "out_feature_indexes": [2, 4, 5, 9],
    # transformer / decoder (shared)
    "dec_layers": 3,
    "group_detr": 13,
    "two_stage": True,
    "num_queries": 300,
    "bbox_reparam": True,
    "lite_refpoint_refine": True,
    # loss / eval / dataset / ema (shared)
    "ia_bce_loss": True,
    "cls_loss_coef": 1,
    "num_select": 300,
    "dataset_file": "coco",
    "square_resize_div_64": True,
    "use_ema": True,
}

# Per-variant deltas. ``projector_scale`` must be a list (build() uses its length). Canonical name =
# dict key; matching is tolerant (see _canonical_variant), so "LWDETR-large" etc. also resolve.
VARIANTS = {
    "LWDETRMedium": {  # scripts/lwdetr_medium_coco_train.sh
        "encoder": "vit_small", "hidden_dim": 256, "sa_nheads": 8, "ca_nheads": 16,
        "dec_n_points": 2, "projector_scale": ["P4"], "drop_path": 0.0,
        "lr_vit_layer_decay": 0.7, "lr_component_decay": 0.7,
    },
    "LWDETRLarge": {  # scripts/lwdetr_large_coco_train.sh
        "encoder": "vit_small", "hidden_dim": 384, "sa_nheads": 12, "ca_nheads": 24,
        "dec_n_points": 4, "projector_scale": ["P3", "P5"], "drop_path": 0.1,
        "lr_vit_layer_decay": 0.7, "lr_component_decay": 0.5,
    },
    "LWDETRXLarge": {  # scripts/lwdetr_xlarge_coco_train.sh
        "encoder": "vit_base", "hidden_dim": 384, "sa_nheads": 12, "ca_nheads": 24,
        "dec_n_points": 4, "projector_scale": ["P3", "P5"], "drop_path": 0.1,
        "weight_decay": 1e-3, "lr_vit_layer_decay": 0.75, "lr_component_decay": 0.5,
    },
}

DEFAULT_MODEL_NAME = "LWDETRMedium"
MODEL_NAME = DEFAULT_MODEL_NAME  # backwards-compatible default


def _normalize(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def canonical_variant(name: str) -> str:
    """Resolve a (possibly loosely-formatted) variant name to its canonical key in VARIANTS."""
    norm = _normalize(name)
    for canonical in VARIANTS:
        if _normalize(canonical) == norm:
            return canonical
    raise ValueError(f"Unknown LW-DETR variant '{name}'. Supported: {list(VARIANTS)}")


def variant_args(name: str = DEFAULT_MODEL_NAME) -> dict:
    """Full arg dict (shared + per-variant delta) for a variant name."""
    return {**_COMMON_ARGS, **VARIANTS[canonical_variant(name)]}


# Backwards-compatible alias: the default (medium) variant's full arg set.
SMALL_ARGS = variant_args(DEFAULT_MODEL_NAME)
DEFAULT_ARGS = SMALL_ARGS  # preferred name (SMALL_ARGS kept as a legacy alias)
GROUP_DETR = _COMMON_ARGS["group_detr"]

# When fine-tuning a checkpoint onto a dataset with a different class count, drop the classification
# heads so they are reinitialized for the new label space (same mechanism as the upstream
# --pretrain_exclude_keys in lwdetr_small_coco_train.sh).
CLASS_HEAD_EXCLUDE_KEYS: List[str] = (
    [f"transformer.enc_out_class_embed.{i}.weight" for i in range(GROUP_DETR)]
    + [f"transformer.enc_out_class_embed.{i}.bias" for i in range(GROUP_DETR)]
    + ["class_embed.weight", "class_embed.bias"]
)


def _find_lwdetr_root() -> Path:
    """Locate the vendored ``third_party/LW-DETR`` directory across local and container layouts."""
    candidates: List[Path] = []
    env_root = os.environ.get("LWDETR_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    # Standard invocation is ``python scripts/train.py`` from the package root, so CWD/parents work
    # both locally and in the container (WORKDIR=/opt/recipe).
    cwd = Path.cwd().resolve()
    candidates.append(cwd / "third_party" / "LW-DETR")
    candidates.extend(p / "third_party" / "LW-DETR" for p in cwd.parents)

    # Also search relative to this file (covers running from a source checkout).
    here = Path(__file__).resolve()
    candidates.extend(p / "third_party" / "LW-DETR" for p in here.parents)

    for candidate in candidates:
        if (candidate / "main.py").exists() and (candidate / "models").is_dir():
            return candidate.resolve()

    raise RuntimeError(
        "Could not locate the vendored LW-DETR source (third_party/LW-DETR). "
        "Set the LWDETR_ROOT environment variable to its path, or run from the package root."
    )


_LWDETR_ON_PATH = False
_TORCH_LOAD_PATCHED = False


def allow_unsafe_torch_load() -> None:
    """Default ``torch.load`` to ``weights_only=False`` for trusted checkpoints (idempotent).

    PyTorch >= 2.6 flipped ``torch.load(weights_only=True)`` by default, which rejects checkpoints
    that pickle non-tensor globals. LW-DETR saves the training ``args`` (an ``argparse.Namespace``)
    inside every checkpoint, so the safe loader raises ``UnpicklingError``. The checkpoints handled
    here are trusted (the user's own weights, or checkpoints this trainer produced), so we restore
    the permissive default. Covers both this package's loads and the vendored ``main.py`` load.
    """
    global _TORCH_LOAD_PATCHED
    if _TORCH_LOAD_PATCHED:
        return
    import functools

    import torch

    _original_load = torch.load

    @functools.wraps(_original_load)
    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _original_load(*args, **kwargs)

    torch.load = _patched_load
    _TORCH_LOAD_PATCHED = True


def ensure_lwdetr_on_path() -> Path:
    """Insert the vendored LW-DETR root onto ``sys.path`` (idempotent) and return it."""
    global _LWDETR_ON_PATH
    root = _find_lwdetr_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    allow_unsafe_torch_load()
    _LWDETR_ON_PATH = True
    return root


_MSDA_COMPILE_CHECKED = False


def maybe_compile_ms_deform_attn() -> None:
    """Opportunistically build LW-DETR's CUDA deformable-attention op for the fast path.

    Correctness never depends on this: when the compiled ``MultiScaleDeformableAttention`` extension
    is absent, the model uses the pure-PyTorch fallback (see the [HAFNIA PATCH] in
    ``models/ops/modules/ms_deform_attn.py``). We only attempt a build when a GPU and ``nvcc`` are
    present (``models/ops/setup.py`` raises without CUDA), so this is a no-op on CPU/build hosts.
    """
    global _MSDA_COMPILE_CHECKED
    if _MSDA_COMPILE_CHECKED:
        return
    _MSDA_COMPILE_CHECKED = True

    if os.environ.get("LWDETR_SKIP_OPS_BUILD"):
        return

    try:
        import MultiScaleDeformableAttention  # type: ignore  # noqa: F401

        return  # already compiled/installed
    except ImportError:
        pass

    import shutil
    import subprocess

    import torch

    if not torch.cuda.is_available() or shutil.which("nvcc") is None:
        # No GPU/compiler available: the pure-PyTorch fallback handles this case.
        return

    ops_dir = _find_lwdetr_root() / "models" / "ops"
    print(f"Building LW-DETR CUDA op for the fast path in {ops_dir} ...")
    try:
        subprocess.run([sys.executable, "setup.py", "build", "install"], cwd=str(ops_dir), check=True)
        print("Built MultiScaleDeformableAttention CUDA op.")
    except Exception as exc:  # noqa: BLE001 - best effort; fallback remains available
        print(f"Could not build CUDA op ({exc}); using the pure-PyTorch deformable-attention fallback.")


def build_args(
    num_classes: int,
    coco_path: str = ".",
    output_dir: str = "output",
    epochs: int = 50,
    batch_size: int = 2,
    lr: Optional[float] = None,
    grad_accumulation_steps: int = 1,  # accepted for interface parity; not used by LW-DETR's main
    resolution: Optional[int] = None,  # accepted for interface parity; LW-DETR uses square_resize_div_64
    pretrain_weights: Optional[str] = None,
    pretrain_exclude_keys: Optional[List[str]] = None,
    device: Optional[str] = None,
    num_workers: int = 2,
    variant: str = DEFAULT_MODEL_NAME,
    resume: Optional[str] = None,
):
    """Build the ``argparse.Namespace`` consumed by ``main.main`` and ``models.build_model``.

    Starts from LW-DETR's own parser defaults (so every expected attribute is present), then
    overlays the chosen ``variant``'s config (medium/large/xlarge) and the per-run values.
    ``num_classes`` sizes the detection head and must equal the number of classes in the (0-indexed)
    COCO export.
    """
    ensure_lwdetr_on_path()
    maybe_compile_ms_deform_attn()
    import torch
    from main import get_args_parser  # type: ignore  # noqa: E402

    args = get_args_parser().parse_args([])

    for key, value in variant_args(variant).items():
        setattr(args, key, value)

    if lr is not None:
        args.lr = lr

    args.num_classes = num_classes  # consumed by our [HAFNIA PATCH] in models/lwdetr.py:build
    args.coco_path = coco_path
    args.output_dir = output_dir
    args.epochs = epochs
    args.batch_size = batch_size
    args.num_workers = num_workers
    args.pretrain_weights = pretrain_weights
    args.pretrain_exclude_keys = pretrain_exclude_keys
    # LW-DETR's main.py restores model+optimizer+lr_scheduler+epoch when args.resume is set (else "").
    args.resume = resume or ""

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = device

    return args


def build_roboflow_coco(image_set, args):
    """Drop-in replacement for ``datasets.coco.build`` that reads the roboflow on-disk layout.

    ``HafniaDataset.to_coco_format`` writes ``<root>/{train,valid,test}/`` folders, each containing
    the images and a ``_annotations.coco.json`` file (0-indexed contiguous ``category_id``s). The
    upstream builder instead expects ``train2017/val2017`` + ``annotations/instances_*.json``, so we
    remap the paths here while reusing LW-DETR's own transforms and dataset class.
    """
    from datasets.coco import (  # type: ignore
        CocoDetection,
        make_coco_transforms,
        make_coco_transforms_square_div_64,
    )

    root = Path(args.coco_path)
    assert root.exists(), f"provided COCO path {root} does not exist"
    paths = {
        "train": (root / "train", root / "train" / "_annotations.coco.json"),
        "val": (root / "valid", root / "valid" / "_annotations.coco.json"),
        "test": (root / "test", root / "test" / "_annotations.coco.json"),
    }
    img_folder, ann_file = paths[image_set.split("_")[0]]

    if getattr(args, "square_resize_div_64", False):
        transforms = make_coco_transforms_square_div_64(image_set)
    else:
        transforms = make_coco_transforms(image_set)
    return CocoDetection(img_folder, ann_file, transforms=transforms)


def install_dataset_bridge() -> None:
    """Monkeypatch LW-DETR's dataset builder to consume the roboflow COCO layout.

    ``datasets.build_dataset`` dispatches to the module-global ``build_coco`` for ``dataset_file ==
    'coco'``, so replacing that name is sufficient.
    """
    ensure_lwdetr_on_path()
    import datasets  # type: ignore

    datasets.build_coco = build_roboflow_coco
