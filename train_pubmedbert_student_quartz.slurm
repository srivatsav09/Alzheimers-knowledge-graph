#!/bin/bash
#SBATCH --job-name=alz-pubmedbert
#SBATCH --account=r00998
#SBATCH --partition=h100-multi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=alz-pubmedbert-%j.out
#SBATCH --error=alz-pubmedbert-%j.err

set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: sbatch $0 DATA_DIR LABEL_MAP OUTPUT_DIR [training options]" >&2
    exit 2
fi

DATA_DIR="$1"
LABEL_MAP="$2"
OUTPUT_DIR="$3"
shift 3

TRAINER="${PUBMEDBERT_TRAINER:-${SLURM_SUBMIT_DIR}/train_pubmedbert_student.py}"
PYTHON_ENV="${PUBMEDBERT_ENV:-/N/slate/${USER}/envs/alz-spacy-scibert}"

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5

for required in "${TRAINER}" "${LABEL_MAP}" \
    "${DATA_DIR}/train.jsonl" "${DATA_DIR}/dev.jsonl"; do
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

export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}"
mkdir -p "${HF_HOME}"

PYTHON_SITE_PACKAGES=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
BUNDLED_CUDNN_LIB="${PYTHON_SITE_PACKAGES}/nvidia/cudnn/lib"
if [[ ! -d "${BUNDLED_CUDNN_LIB}" ]]; then
    echo "PyTorch bundled cuDNN directory not found: ${BUNDLED_CUDNN_LIB}" >&2
    exit 2
fi
export LD_LIBRARY_PATH="${BUNDLED_CUDNN_LIB}:${LD_LIBRARY_PATH:-}"

python - <<'PY' || {
import torch
import transformers

assert torch.cuda.is_available()
layer = torch.nn.LSTM(8, 8, batch_first=True).cuda()
layer(torch.randn(1, 4, 8, device="cuda"))
torch.cuda.synchronize()
print(
    f"Transformers={transformers.__version__} PyTorch={torch.__version__} "
    f"CUDA={torch.version.cuda} cuDNN={torch.backends.cudnn.version()}",
    flush=True,
)
PY
    echo "Transformers or CUDA-enabled PyTorch is unavailable in ${PYTHON_ENV}." >&2
    exit 2
}

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader

python "${TRAINER}" \
    --data-dir "${DATA_DIR}" \
    --label-map "${LABEL_MAP}" \
    --output-dir "${OUTPUT_DIR}" \
    --device cuda \
    "$@"

