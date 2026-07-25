# Using slim Debian base image - CUDA/cuDNN will come from PyTorch wheels
FROM debian:bookworm-slim

# Install uv, OpenCV deps, and a C/C++ toolchain for LW-DETR's optional deformable-attention op.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    git \
    build-essential \
    ninja-build \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

# Copy trainer files in the docker image
ENV TRAINER_PACKAGE_DIR=/opt/recipe
WORKDIR $TRAINER_PACKAGE_DIR

# Copy only dependency files first for caching
COPY pyproject.toml uv.lock .python-version README.md ./

# Install dependencies (cached if deps didn't change)
RUN uv sync --no-cache --locked

# Weighted Boxes Fusion for scripts/ensemble_eval.py. Installed outside uv.lock (a separate step) so
# the locked CUDA-torch resolution stays untouched; pulls numba/llvmlite (Linux wheels available).
RUN uv pip install ensemble-boxes==1.0.9

# Now copy the rest of the Trainer Package (source) files, including third_party/LW-DETR
COPY . .

# Adds the virtual environment in path to make it "system wide"
# Commands can be executed with out 'uv run': "uv run hafnia profile ls" -> "hafnia profile ls"
ENV PATH="${TRAINER_PACKAGE_DIR}/.venv/bin:$PATH"

# Make the vendored LW-DETR source importable for every invocation (top-level modules: main,
# engine, models, datasets, util). trainer_lwdetr.lwdetr_config also adds it at runtime, but set it
# here too so `import main` works regardless of entrypoint.
ENV PYTHONPATH="${TRAINER_PACKAGE_DIR}/third_party/LW-DETR:${TRAINER_PACKAGE_DIR}/src:${TRAINER_PACKAGE_DIR}/scripts"

# Best-effort build of the LW-DETR deformable-attention CUDA op. Succeeds only on a GPU build host
# with nvcc (i.e. an nvidia/cuda:*-devel base); otherwise it is skipped and the pure-PyTorch
# fallback is used at runtime. To force the fast path, switch the base image to nvidia/cuda:*-devel.
RUN cd third_party/LW-DETR/models/ops && (python setup.py build install || \
    echo "Skipping MultiScaleDeformableAttention build (no CUDA at build time); using PyTorch fallback.")

# --- Offline-safety: the Hafnia platform runs the container with NO network, so any runtime
# download hangs (curl timeout / return 28). All MODEL weights come from local files the user passes
# via --weights, but a few libraries fetch weight-independent assets at runtime. Handle them here at
# BUILD time (network is available during build) so training never reaches out at run time.

# 1. transformers (D-FINE): load purely from the local HF directory; never ping the HF Hub.
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

# 2. Ultralytics (YOLO): pre-cache the Arial.ttf font it downloads for plotting into the image's
#    config dir, so plotting works offline. (The AMP self-check that pulls yolo26n.pt is disabled in
#    yolo_runner via amp=False.)
RUN mkdir -p /root/.config/Ultralytics && \
    curl -fsSL https://ultralytics.com/assets/Arial.ttf -o /root/.config/Ultralytics/Arial.ttf \
    || echo "Arial.ttf prefetch skipped (offline build); YOLO will warn but continue."

# Expose the GPU to the nvidia container runtime. The slim base (unlike nvidia/cuda images) does not
# set these, so `docker run --runtime nvidia` would inject no GPU and torch falls back to CPU.
# Placed last so it doesn't invalidate the cached dependency layers.
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
