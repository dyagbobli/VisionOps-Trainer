import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Type, Union

import numpy as np
import torch
from hafnia.dataset.benchmark.inference_model import ImageType, InferenceModel
from hafnia.dataset.hafnia_dataset_types import ModelInfo, TaskInfo
from hafnia.dataset.primitives import Bbox, Primitive
from hafnia.log import user_logger
from PIL import Image
from pydantic import BaseModel

from trainer_lwdetr import lwdetr_config

MODEL_CONFIG_NAME = "model_config.json"


@dataclass
class ModelOption:
    name: str
    pretrained: bool
    supported: bool


# Supported LW-DETR variants (medium/large/xlarge). Each maps to an architecture defined in
# ``lwdetr_config.VARIANTS`` that matches the official ``LWDETR_<variant>`` checkpoints. The variant
# is carried in the model archive's ``name`` field, so loading/training builds the matching arch.
MODEL_OPTIONS = [
    ModelOption(name=name, pretrained=True, supported=True) for name in lwdetr_config.VARIANTS
]
PATH_PRETRAINED_MODELS = Path(__file__).parent.parent.parent / "pretrained_models"


class InitModelConfig(BaseModel):
    """Serializable description of a model: variant name, task (class space) and weights path.

    Persisted as a single compressed archive (``model_config.json`` + the ``.pth`` weights), exactly
    like the RF-DETR trainer package, so checkpoints round-trip through the Hafnia model/checkpoint
    folders unchanged.
    """

    name: str
    task: TaskInfo
    model_weight_path: Optional[str]

    @property
    def num_classes(self) -> int:
        # Category ids in the Hafnia COCO export are 0-indexed and contiguous, so the detection-head
        # size equals the number of classes.
        return len(self.task.classes)

    def build_model(self, use_weights: bool = True):
        """Build the LW-DETR model (and postprocessors) for this config, optionally loading weights."""
        weights = self.model_weight_path if use_weights else None
        primitive, model, postprocessors = primitive_and_model_from_name(
            self.name, num_classes=self.num_classes, model_weights=weights
        )
        return primitive, model, postprocessors

    def save_model(self, path_archive: Union[str, Path]):
        """Save the model as a single compressed (zip) archive at ``path_archive``.

        The archive bundles the serialized model config (with a relative weight path) together
        with the weights file. Any existing archive at the destination is overwritten.
        """
        path_archive = Path(path_archive)
        path_archive.parent.mkdir(parents=True, exist_ok=True)

        # The config stores the weights as a relative filename so it resolves inside the archive.
        weight_name = None
        if self.model_weight_path is not None:
            weight_name = Path(self.model_weight_path).name
        config_json = self.model_copy(update={"model_weight_path": weight_name}).model_dump_json(indent=4)

        with zipfile.ZipFile(path_archive, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(MODEL_CONFIG_NAME, config_json)
            if self.model_weight_path is not None:
                archive.write(self.model_weight_path, arcname=weight_name)

    @staticmethod
    def load_model(path_archive: Union[str, Path], use_weights: bool) -> "InitModelConfig":
        path_archive = Path(path_archive)
        # The weights are extracted to a temporary directory that persists for the lifetime of
        # the process, so they remain on disk when the model is built later.
        extract_dir = Path(tempfile.mkdtemp(prefix="trainer_model_"))
        model_config: InitModelConfig = _load_config_and_weights(path_archive, extract_dir)

        if use_weights and model_config.model_weight_path is None:
            user_logger.warning(
                f"The specified model '{path_archive}' does not have pretrained weights available, but "
                "'pretrained=True' was set. The model will be trained from scratch."
            )

        if not use_weights and model_config.model_weight_path is not None:
            user_logger.warning(
                f"The specified model '{path_archive}' has pretrained weights available, but "
                "'pretrained=False' was set. The pretrained weights will not be used."
            )
        return model_config


class InferenceConfig(BaseModel):
    compile: bool = True
    batch_size: int = 1
    threshold: float = 0.05


class WrappedModel(InferenceModel):
    def __init__(
        self,
        model: torch.nn.Module,
        postprocessors: dict,
        task: TaskInfo,
        inference_config: InferenceConfig,
        device: Optional[str] = None,
    ):
        self.model = model
        self.postprocessors = postprocessors
        self.task = task
        self.inference_config = inference_config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.model.eval()

        lwdetr_config.ensure_lwdetr_on_path()
        from datasets.coco import make_coco_transforms_square_div_64  # type: ignore

        # Reuse LW-DETR's exact validation transform (SquareResize(640) + ToTensor + Normalize) so
        # inference preprocessing matches training/eval. The transform accepts target=None.
        self._transform = make_coco_transforms_square_div_64("val")

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(name=self.model.__class__.__name__, tasks=[self.task])

    def optimize_for_inference(self):
        self.model.eval()
        if self.inference_config.compile:
            try:
                self.model = torch.compile(self.model)
            except Exception as exc:  # torch.compile is best-effort; never fatal for inference
                user_logger.warning(f"torch.compile failed ({exc}); continuing without compilation.")

    @torch.no_grad()
    def predict(self, images: Union[ImageType, List[ImageType]], sample_dict: Optional[dict] = None) -> List[Primitive]:
        # Hafnia passes a single image (H, W, C) numpy array per call (see RF-DETR trainer package).
        image = np.asarray(images)
        image_h, image_w = image.shape[:2]

        img_pil = Image.fromarray(image)
        img_tensor, _ = self._transform(img_pil, None)
        img_tensor = img_tensor.to(self.device)

        outputs = self.model([img_tensor])

        # PostProcess scales the normalized boxes back to the *original* image size, so we pass the
        # original (h, w). Square-resize maps the full image to the full square, so this is exact.
        target_sizes = torch.as_tensor([[image_h, image_w]], device=self.device)
        results = self.postprocessors["bbox"](outputs, target_sizes)[0]
        return to_bbox_primitives(
            results,
            image_shape=(image_h, image_w),
            threshold=self.inference_config.threshold,
            bbox_task=self.task,
        )

    @staticmethod
    def load_model(path_archive: Union[str, Path], inference_config: InferenceConfig) -> "WrappedModel":
        path_archive = Path(path_archive)
        # Weights are extracted into a temporary directory and loaded into the model while the
        # directory is still alive; the extracted file is no longer needed once the model is built.
        with tempfile.TemporaryDirectory(prefix="trainer_model_") as extract_dir:
            model_config = _load_config_and_weights(path_archive, Path(extract_dir))
            primitive, model, postprocessors = primitive_and_model_from_name(
                model_config.name,
                num_classes=len(model_config.task.classes),
                model_weights=model_config.model_weight_path,
            )

        if primitive != model_config.task.primitive:
            raise ValueError(
                f"Model '{model_config.name}' is associated with primitive '{primitive.__name__}', "
                f"but the task in the config file requires primitive '{model_config.task.primitive.__name__}'."
            )

        return WrappedModel(
            model=model,
            postprocessors=postprocessors,
            task=model_config.task,
            inference_config=inference_config,
        )


def _load_config_and_weights(path_archive: Path, extract_dir: Path) -> InitModelConfig:
    """Read the model config from a zipped model archive and extract its weights into ``extract_dir``.

    The returned config's ``model_weight_path`` is rewritten to the absolute path of the extracted
    weights file, or left as ``None`` when the archive contains no weights.
    """
    with zipfile.ZipFile(path_archive, "r") as archive:
        model_config = InitModelConfig.model_validate_json(archive.read(MODEL_CONFIG_NAME))
        if model_config.model_weight_path is not None:
            weight_name = Path(model_config.model_weight_path).name
            archive.extract(weight_name, path=extract_dir)
            model_config.model_weight_path = (extract_dir / weight_name).as_posix()
    return model_config


def _normalize_model_name(name: str) -> str:
    """Normalize a model name for tolerant matching (e.g. 'LWDETR-medium' == 'LWDETRMedium')."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def primitive_and_model_from_name(
    model_name: str,
    num_classes: int,
    model_weights: Optional[str] = None,
) -> Tuple[Type[Primitive], torch.nn.Module, dict]:
    """Build an LW-DETR model + postprocessors and optionally load weights from a ``.pth`` file.

    ``model_name`` selects the variant (medium/large/xlarge); the architecture is built to
    match so weights load correctly. ``model_weights`` may be ``None`` (random init, e.g.
    ``--no-pretrained``) or a path to a checkpoint produced either by this trainer package or by
    upstream LW-DETR (state dict stored under the ``model`` key; raw state dicts are also accepted).
    """
    variant = lwdetr_config.canonical_variant(model_name)  # raises if unknown

    lwdetr_config.ensure_lwdetr_on_path()
    from models import build_model  # type: ignore

    state_dict = None
    if model_weights is not None:
        checkpoint = torch.load(model_weights, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        # Build the classification head to match the checkpoint's actual size. A checkpoint may have
        # been trained with num_classes = max_category_id + 1 (e.g. 1-indexed ids), which can differ
        # from the number of named classes in the config. load_state_dict raises on size mismatch.
        ckpt_num_classes = _state_dict_num_classes(state_dict)
        if ckpt_num_classes is not None and ckpt_num_classes != num_classes:
            user_logger.warning(
                f"Checkpoint classification head has {ckpt_num_classes} outputs but the config lists "
                f"{num_classes} classes; building the head with {ckpt_num_classes} to match the weights."
            )
            num_classes = ckpt_num_classes

    args = lwdetr_config.build_args(num_classes=num_classes, variant=variant)
    model, _criterion, postprocessors = build_model(args)

    if state_dict is not None:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            user_logger.info(f"Loaded weights with {len(missing)} missing key(s) (e.g. {missing[:3]}).")
        if unexpected:
            user_logger.info(f"Loaded weights with {len(unexpected)} unexpected key(s) (e.g. {unexpected[:3]}).")

    return Bbox, model, postprocessors


def _state_dict_num_classes(state_dict: dict) -> Optional[int]:
    """Infer the detection-head size (num_classes) from a checkpoint's ``class_embed.weight``."""
    weight = state_dict.get("class_embed.weight")
    if weight is None:
        return None
    return int(weight.shape[0])


def checkpoint_num_classes(weights_path: Union[str, Path]) -> Optional[int]:
    """Read the classification-head size from a checkpoint ``.pth`` without building the model."""
    lwdetr_config.allow_unsafe_torch_load()
    checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    return _state_dict_num_classes(state_dict)


def to_bbox_primitives(
    results: dict,
    image_shape: Tuple[int, int],
    threshold: float,
    bbox_task: TaskInfo,
) -> List[Bbox]:
    """Convert LW-DETR PostProcess output (xyxy pixels, scores, labels) into Hafnia ``Bbox``es.

    ``label`` from the model equals the 0-indexed Hafnia ``class_idx`` directly, because the COCO
    export uses contiguous 0-indexed ``category_id``s that match the class-embedding output order.
    Boxes come back in absolute pixels of the original image and are normalized here.
    """
    image_h, image_w = image_shape
    boxes = results["boxes"].detach().cpu()
    scores = results["scores"].detach().cpu()
    labels = results["labels"].detach().cpu()
    num_classes = len(bbox_task.classes)

    predictions: List[Bbox] = []
    for box, score, label in zip(boxes, scores, labels):
        confidence = float(score)
        if confidence < threshold:
            continue
        class_idx = int(label)
        if class_idx >= num_classes:  # safety guard; should not happen with a matched head
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        predictions.append(
            Bbox(
                height=(y1 - y0) / image_h,
                width=(x1 - x0) / image_w,
                top_left_x=x0 / image_w,
                top_left_y=y0 / image_h,
                class_idx=class_idx,
                class_name=bbox_task.classes[class_idx].name,
                confidence=confidence,
                ground_truth=False,
            )
        )
    return predictions
