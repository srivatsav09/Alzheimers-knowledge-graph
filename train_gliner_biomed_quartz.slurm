#!/bin/bash
#SBATCH --job-name=alz-gliner-ft
#SBATCH --account=r00998
#SBATCH --partition=h100-multi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=alz-gliner-ft-%j.out
#SBATCH --error=alz-gliner-ft-%j.err

set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: sbatch $0 MODEL_DATA_DIR OUTPUT_DIR [training options]" >&2
    exit 2
fi

MODEL_DATA_DIR="$1"
OUTPUT_DIR="$2"
shift 2

TRAINER="${GLINER_TRAINER_SCRIPT:-${SLURM_SUBMIT_DIR}/train_gliner_biomed.py}"
PYTHON_ENV="${GLINER_ENV:-/N/slate/${USER}/envs/pmc-docling-cu126}"

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5

for required in "${TRAINER}" "${MODEL_DATA_DIR}/gliner/train.json" \
    "${MODEL_DATA_DIR}/gliner/dev.json"; do
    if [[ ! -f "${required}" ]]; then
        echo "Required file not found: ${required}" >&2
        exit 2
    fi
done
if [[ ! -f "${PYTHON_ENV}/bin/activate" ]]; then
    echo "Python environment not found: ${PYTHON_ENV}" >&2
    exit 2
fi
source "${PYTHON_ENV}/bin/activate"

PYTHON_SITE_PACKAGES=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
BUNDLED_CUDNN_LIB="${PYTHON_SITE_PACKAGES}/nvidia/cudnn/lib"
if [[ ! -d "${BUNDLED_CUDNN_LIB}" ]]; then
    echo "PyTorch bundled cuDNN directory not found: ${BUNDLED_CUDNN_LIB}" >&2
    exit 2
fi
export LD_LIBRARY_PATH="${BUNDLED_CUDNN_LIB}:${LD_LIBRARY_PATH:-}"

python - <<'PY' || {
import accelerate
import gliner
import google.protobuf
import sentencepiece
import torch

assert torch.cuda.is_available()
layer = torch.nn.LSTM(8, 8, batch_first=True).cuda()
layer(torch.randn(1, 4, 8, device="cuda"))
torch.cuda.synchronize()
print(f"PyTorch={torch.__version__} CUDA={torch.version.cuda} cuDNN={torch.backends.cudnn.version()}", flush=True)
PY
    echo "GLiNER training dependencies, tokenizer dependencies, or CUDA PyTorch are unavailable in ${PYTHON_ENV}." >&2
    echo "Check the bundled cuDNN path and traceback above." >&2
    exit 2
}

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader

python "${TRAINER}" \
    --train "${MODEL_DATA_DIR}/gliner/train.json" \
    --dev "${MODEL_DATA_DIR}/gliner/dev.json" \
    --output-dir "${OUTPUT_DIR}" \
    "$@"
