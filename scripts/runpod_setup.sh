#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod, with the network volume mounted at /workspace.
# Safe to re-run on every new pod: finished steps are skipped.
#
#   cd /workspace/notch && bash scripts/runpod_setup.sh
#   source /workspace/notch_env.sh

set -euo pipefail  # stop at the first error, unset variable, or failed pipe

# 1. Keep everything on the volume. The pod's own disk is wiped when it stops,
#    so Python, caches, datasets and checkpoints all live under /workspace.
cat > /workspace/notch_env.sh <<'EOF'
export STABLEWM_HOME=/workspace/stablewm
export HF_HOME=/workspace/.hf
export UV_CACHE_DIR=/workspace/.uv-cache
export UV_PYTHON_INSTALL_DIR=/workspace/.uv-python
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"
export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy
export HF_HUB_ENABLE_HF_TRANSFER=0   # RunPod sets 1; hf_transfer is not installed
EOF
source /workspace/notch_env.sh
grep -q notch_env.sh ~/.bashrc || echo "source /workspace/notch_env.sh" >> ~/.bashrc
mkdir -p "$STABLEWM_HOME/datasets" "$STABLEWM_HOME/checkpoints"

# 2. System tool for unpacking .tar.zst archives.
command -v zstd > /dev/null || (apt-get update -qq && apt-get install -y -qq zstd)

# 3. uv, then the project's exact dependencies from uv.lock.
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync

# 4. Datasets: download the archive once, unpack the .h5 into $STABLEWM_HOME/datasets.
fetch_dataset() {
    local repo=$1 name=$2
    if [ -f "$STABLEWM_HOME/datasets/$name.h5" ]; then
        echo "$name.h5 already there"
        return
    fi
    local tmp="$STABLEWM_HOME/downloads/$name"
    uv run hf download "$repo" --repo-type dataset --local-dir "$tmp"
    tar --zstd --no-same-owner -xvf "$tmp"/*.tar.zst -C "$tmp"
    find "$tmp" -name "*.h5" -exec mv {} "$STABLEWM_HOME/datasets/" \;
    rm -rf "$tmp"  # the archive is no longer needed
}
fetch_dataset quentinll/lewm-tworooms tworoom
# fetch_dataset quentinll/lewm-pusht pusht_expert_train   # uncomment when needed

# 5. Check.
ls -lh "$STABLEWM_HOME/datasets"
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run python -c "import torch, stable_worldmodel; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
