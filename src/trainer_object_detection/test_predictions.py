"""Produce TEST-split predictions in the native Hafnia format (the AI-City submission artifact).

Every training run should emit `outputs-*.tar.gz` = the model's predictions on the test split (an
`object_detection/predictions` task in `annotations.parquet`). rfdetr/lwdetr already expose a Hafnia
`WrappedModel`; dfine/yolo get lightweight `InferenceModel` adapters here so a single helper,
`write_test_predictions`, works for all four families via `run_inference_on_dataset`.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from hafnia.dataset.benchmark.benchmark import run_inference_on_dataset
from hafnia.dataset.benchmark.inference_model import ImageType, InferenceModel
from hafnia.dataset.dataset_names import SampleField
from hafnia.dataset.hafnia_dataset import HafniaDataset
from hafnia.dataset.hafnia_dataset_types import ModelInfo, TaskInfo
from hafnia.dataset.primitives import Bbox
from hafnia.log import user_logger
from PIL import Image


def _bbox(x: float, y: float, w: float, h: float, W: float, H: float, idx: int, name: str, conf: float, task: str) -> Bbox:
    b = Bbox.from_coco(bbox=[x, y, w, h], height=H, width=W)  # normalizes to fractions
    b.class_idx, b.class_name, b.confidence, b.ground_truth, b.task_name = idx, name, float(conf), False, task
    return b


class DFineInferenceModel(InferenceModel):
    """HF D-FINE wrapped as a Hafnia InferenceModel (predict(image) -> List[Bbox])."""

    def __init__(self, model_dir: str, task: TaskInfo, threshold: float = 0.05, device: Optional[str] = None):
        from transformers import AutoImageProcessor, DFineForObjectDetection

        self.task = task
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(model_dir)
        self.model = DFineForObjectDetection.from_pretrained(model_dir).to(self.device).eval()

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(name="dfine", tasks=[self.task])

    def optimize_for_inference(self):  # nothing to do (no torch.compile -> avoids Triton on Windows)
        pass

    @torch.no_grad()
    def predict(self, images: ImageType, sample_dict: Optional[dict] = None) -> List[Bbox]:
        im = Image.fromarray(np.asarray(images)).convert("RGB")
        W, H = im.size
        res = self.proc.post_process_object_detection(
            self.model(**self.proc(images=im, return_tensors="pt").to(self.device)),
            threshold=self.threshold, target_sizes=torch.tensor([[H, W]]))[0]
        out = []
        for box, score, label in zip(res["boxes"].cpu(), res["scores"].cpu(), res["labels"].cpu()):
            li = int(label)
            if li >= len(self.task.classes):
                continue
            x1, y1, x2, y2 = box.tolist()
            out.append(_bbox(x1, y1, x2 - x1, y2 - y1, W, H, li, self.task.classes[li].name, score, self.task.name))
        return out


class YoloInferenceModel(InferenceModel):
    """Ultralytics YOLO wrapped as a Hafnia InferenceModel."""

    def __init__(self, weights: str, task: TaskInfo, threshold: float = 0.001, device: Optional[str] = None):
        from ultralytics import YOLO

        self.task = task
        self.threshold = threshold
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(weights)

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(name="yolo", tasks=[self.task])

    def optimize_for_inference(self):
        pass

    def predict(self, images: ImageType, sample_dict: Optional[dict] = None) -> List[Bbox]:
        im = np.asarray(images)
        H, W = im.shape[:2]
        r = self.model.predict(im, conf=self.threshold, device=self.device, verbose=False)[0]
        out = []
        for box, score, cls in zip(r.boxes.xyxy.cpu(), r.boxes.conf.cpu(), r.boxes.cls.cpu()):
            li = int(cls)
            if li >= len(self.task.classes):
                continue
            x1, y1, x2, y2 = box.tolist()
            out.append(_bbox(x1, y1, x2 - x1, y2 - y1, W, H, li, self.task.classes[li].name, score, self.task.name))
        return out


def build_inference_model(family: str, weights: str, task: TaskInfo, threshold: float = 0.001) -> InferenceModel:
    """Return a Hafnia InferenceModel for a trained checkpoint of any family."""
    if family == "dfine":
        return DFineInferenceModel(weights, task, threshold=max(threshold, 0.0))
    if family == "yolo":
        return YoloInferenceModel(weights, task, threshold=threshold)
    if family == "rfdetr":
        from trainer_object_detection.wrapped_model import InferenceConfig, WrappedModel

        wm = WrappedModel.load_model(weights, inference_config=InferenceConfig(threshold=threshold, compile=False))
        wm.optimize_for_inference()
        return wm
    if family == "lwdetr":
        from trainer_lwdetr import lwdetr_config
        from trainer_lwdetr.wrapped_model import InferenceConfig, WrappedModel

        lwdetr_config.ensure_lwdetr_on_path()
        wm = WrappedModel.load_model(weights, inference_config=InferenceConfig(threshold=threshold, compile=False))
        wm.optimize_for_inference()
        return wm
    raise ValueError(f"Unknown family {family!r}")


def write_test_predictions(model: InferenceModel, dataset_test: HafniaDataset, out_dir: Path) -> HafniaDataset:
    """Run the model on the test split and write predictions in native Hafnia format (the AI-City
    submission artifact: annotations.parquet/.jsonl + dataset_info.json). Returns the prediction
    dataset (so the caller can score it if the test split happens to have GT)."""
    predictions = run_inference_on_dataset(dataset=dataset_test, model=model)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Preserve a STABLE per-image key (the content-hash basename) in remote_path BEFORE dropping
    # file_path. The evaluator (evaluate_submission.py) aligns predictions to GT by this filename
    # stem; without it every sample keys to "" and all boxes collapse onto one image.
    import polars as pl

    s = predictions.samples
    if SampleField.FILE_PATH in s.columns:
        base = pl.col(SampleField.FILE_PATH).str.replace_all(r"\\", "/").str.split("/").list.last()
        if SampleField.REMOTE_PATH in s.columns:
            base = (pl.when(pl.col(SampleField.REMOTE_PATH).is_not_null() & (pl.col(SampleField.REMOTE_PATH) != ""))
                    .then(pl.col(SampleField.REMOTE_PATH)).otherwise(base))
        predictions.samples = s.with_columns(base.alias(SampleField.REMOTE_PATH))
    # Drop absolute-path columns before writing (write_annotations relativizes them, else errors).
    drop_cols = [SampleField.FILE_PATH, SampleField.VIDEO_INFO, SampleField.CAMERA_INFO, SampleField.META]
    predictions.samples = predictions.samples.drop(drop_cols, strict=False)
    predictions.write_annotations(out_dir)
    user_logger.info(f"Wrote TEST predictions (Hafnia format / AI-City submission) to {out_dir}")
    return predictions
