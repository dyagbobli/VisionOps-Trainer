"""D-FINE training via HF `Trainer`.

Ties together the data layer (`dfine_data`) and the model (`dfine_model`):
build datasets + processor + model, then run `Trainer` with our collator. A `max_steps`
smoke-test path lets us confirm the loss decreases before committing to a full run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from transformers import AutoImageProcessor, Trainer, TrainingArguments

from trainer_object_detection.dfine_data import (
    DFINE_CHECKPOINT,
    CocoDetectionDataset,
    class_names,
    make_collate_fn,
)
from trainer_object_detection.dfine_model import build_model


def train(
    prepared_dir: Path = Path(".data/prepared/dfine"),
    output_dir: Path = Path(".data/experiments/dfine"),
    epochs: int = 10,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    max_steps: int = -1,  # >0 -> smoke test, overrides epochs
    eval_strategy: str = "epoch",
    logging_steps: int = 50,
    checkpoint: str = DFINE_CHECKPOINT,  # pretrained weights; override to switch D-FINE variant
    resume: Optional[str] = None,  # path to a `checkpoint-<step>/` dir to continue from; local-only
):
    from trainer_object_detection import gpu_utils

    has_cuda = torch.cuda.is_available()
    names = class_names(prepared_dir)
    print(f"device={'cuda' if has_cuda else 'cpu'} | classes={len(names)} | checkpoint={checkpoint}")
    # HF Trainer fans out across all visible GPUs automatically: DataParallel in a single process,
    # or DDP when launched under torchrun (it reads LOCAL_RANK). per_device_train_batch_size means
    # the effective batch is batch_size * num_gpus. Nothing here pins the model to one device.
    gpu_utils.log_gpu_topology(print)

    processor = AutoImageProcessor.from_pretrained(checkpoint)
    model = build_model(names, checkpoint=checkpoint)
    train_ds = CocoDetectionDataset(prepared_dir, "train")
    eval_ds = CocoDetectionDataset(prepared_dir, "val")

    smoke = max_steps and max_steps > 0
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=max_steps if smoke else -1,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=has_cuda,  # Ada/Ampere bf16: stable for detection losses
        eval_strategy="no" if smoke else eval_strategy,
        save_strategy="no" if smoke else "epoch",
        logging_steps=logging_steps if not smoke else max(1, max_steps // 4),
        remove_unused_columns=False,  # our Dataset yields (image, target), not column dicts
        label_names=["labels"],
        dataloader_num_workers=0,  # Windows-safe
        # DDP (torchrun) safety: D-FINE has no unused parameters, so disabling the search avoids the
        # extra reduction pass. Harmless for single-GPU / DataParallel runs.
        ddp_find_unused_parameters=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        data_collator=make_collate_fn(processor),
        train_dataset=train_ds,
        eval_dataset=None if smoke else eval_ds,
    )
    # resume: a `checkpoint-<step>/` dir restores model+optimizer+LR+step (HF Trainer). Ignored in
    # smoke tests (no checkpoints are written then). None -> fresh run.
    resume_from = resume if (resume and not smoke) else None
    result = trainer.train(resume_from_checkpoint=resume_from)
    print("train metrics:", result.metrics)
    if not smoke:
        processor.save_pretrained(output_dir)
        trainer.save_model(str(output_dir))
        print("saved model + processor to", output_dir)
    return trainer, processor
