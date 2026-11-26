#!/bin/bash
#SBATCH --job-name=alz-gliner-zero
#SBATCH --account=r00998
#SBATCH --partition=h100-multi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=alz-gliner-zero-%j.out
#SBATCH --error=alz-gliner-zero-%j.err

set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: sbatch $0 INPUT_JSONL LABEL_MAP_JSON OUTPUT_JSONL [runner options]" >&2
    exit 2
fi

INPUT_JSONL="$1"
LABEL_MAP_JSON="$2"
OUTPUT_JSONL="$3"
shift 3

RUNNER="${GLINER_RUNNER_SCRIPT:-${SLURM_SUBMIT_DIR}/run_gliner_zero_shot.py}"
PYTHON_ENV="${GLINER_ENV:-/N/slate/${USER}/envs/pmc-docling-cu126}"

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5

if [[ ! -f "${RUNNER}" ]]; then
    echo "GLiNER runner not found: ${RUNNER}" >&2
    exit 2
fi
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
    echo "GLiNER, protobuf, sentencepiece, or CUDA-enabled PyTorch is unavailable in ${PYTHON_ENV}." >&2
    echo "Check the bundled cuDNN path and traceback above." >&2
    exit 2
}

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader

python "${RUNNER}" \
    --input "${INPUT_JSONL}" \
    --label-map "${LABEL_MAP_JSON}" \
    --output "${OUTPUT_JSONL}" \
    --device cuda \
    "$@"
