"""D-FINE model builder: load the pretrained detector re-headed for our classes.

`from_pretrained(..., num_labels=N, ignore_mismatched_sizes=True)` keeps the COCO-pretrained
backbone/encoder/decoder weights but drops the 80-class classification head and attaches a fresh
N-class head, so we fine-tune on our dataset's classes.
"""

from __future__ import annotations

from transformers import DFineForObjectDetection

from trainer_object_detection.dfine_data import DFINE_CHECKPOINT


def build_model(class_names: list[str], checkpoint: str = DFINE_CHECKPOINT) -> DFineForObjectDetection:
    id2label = {i: name for i, name in enumerate(class_names)}
    label2id = {name: i for i, name in enumerate(class_names)}
    model = DFineForObjectDetection.from_pretrained(
        checkpoint,
        num_labels=len(class_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,  # drop 80-class COCO head -> fresh head for our classes
    )
    return model
