#!/bin/bash
# Repeatable VisionOps training job — handles ALL four families, single- and multi-GPU.
# Submit from the package dir (with .venv already built). Override knobs at submit time, e.g.:
#     MODEL=lwdetr WEIGHTS=pretrained_models/LWDETRLarge.zip BATCH=4 sbatch --gres=gpu:4 scripts/hpc_train.sbatch
#
#SBATCH --job-name=visionops-train
#SBATCH --gres=gpu:2                 # request N GPUs; override at submit: sbatch --gres=gpu:4 ...
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=train_%j.log

set -euo pipefail
MODEL="${MODEL:-dfine}"
WEIGHTS="${WEIGHTS:-pretrained_models/dfine-large-coco}"
DATASET="${DATASET:-.data/datasets/visionops-data}"
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-4}"

# Resume a preempted/timed-out run: RESUME=1 auto-detects the newest checkpoint for this family;
# RESUME_FROM=<path> resumes a specific one (overrides RESUME). Empty -> fresh run.
RESUME="${RESUME:-}"; RESUME_FROM="${RESUME_FROM:-}"
RESUME_ARGS=""
if [ -n "$RESUME_FROM" ]; then RESUME_ARGS="--resume-from $RESUME_FROM"; elif [ -n "$RESUME" ]; then RESUME_ARGS="--resume"; fi

module load python/3.12.1 2>/dev/null || true
source .venv/bin/activate

# Use ALL GPUs SLURM allocated. --batch-size is PER GPU -> effective batch = BATCH * NGPU.
NGPU=$(nvidia-smi -L | wc -l)
echo ">> $MODEL | epochs=$EPOCHS | batch=$BATCH/GPU | GPUs=$NGPU | resume='${RESUME_ARGS:-none}'"

# DETR families (dfine/rfdetr/lwdetr) scale via torchrun DDP. YOLO scales IN-PROCESS (Ultralytics
# spawns its own DDP from a device list) and must NOT be launched under torchrun.
# $RESUME_ARGS is intentionally unquoted so "--resume-from <path>" splits into two tokens (empty -> nothing).
if [ "$NGPU" -gt 1 ] && [ "$MODEL" != "yolo" ]; then
  torchrun --nproc_per_node="$NGPU" --master_port=$((20000 + SLURM_JOB_ID % 20000)) \
      scripts/train.py --model "$MODEL" --weights "$WEIGHTS" --dataset-path "$DATASET" \
      --epochs "$EPOCHS" --batch-size "$BATCH" $RESUME_ARGS
else
  # single-GPU (any family) OR multi-GPU YOLO. Unset SLURM distributed vars so DETR single-GPU runs
  # don't try DDP, and YOLO sees a clean env to build its own [0,1,..] device list.
  unset SLURM_PROCID RANK WORLD_SIZE LOCAL_RANK
  python scripts/train.py --model "$MODEL" --weights "$WEIGHTS" --dataset-path "$DATASET" \
      --epochs "$EPOCHS" --batch-size "$BATCH" $RESUME_ARGS
fi
