#!/bin/bash
#SBATCH --job-name=alz-rel-student
#SBATCH --account=r00998
#SBATCH --partition=h100-single
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=alz-rel-student-%j.out
#SBATCH --error=alz-rel-student-%j.err

# Usage: sbatch train_relation_student_quartz.slurm TRAIN_JSONL DEV_JSONL ENCODER_DIR OUTPUT_DIR [training options]
# Example:
#   sbatch train_relation_student_quartz.slurm relation_teacher/qwen32b_v2_train.filtered.jsonl \
#       relation_dev/dev_relations_silver_v1.jsonl models/alzheimers_pubmedbert_student_v1/model-last/encoder \
#       models/alzheimers_relation_student_v1

set -euo pipefail

if (( $# < 4 )); then
    echo "Usage: sbatch $0 TRAIN_JSONL DEV_JSONL ENCODER_DIR OUTPUT_DIR [training options]" >&2
    exit 2
fi
TRAIN="$1"; DEV="$2"; ENCODER="$3"; OUTPUT_DIR="$4"
shift 4

TRAINER="${SLURM_SUBMIT_DIR}/train_relation_student.py"
PYTHON_ENV="${PUBMEDBERT_ENV:-/N/slate/${USER}/envs/alz-spacy-scibert}"

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5

for required in "${TRAINER}" "${SLURM_SUBMIT_DIR}/relation_schema.json" "${TRAIN}" "${DEV}" "${ENCODER}/config.json"; do
    if [[ ! -f "${required}" ]]; then
        echo "Required file not found: ${required}" >&2
        exit 2
    fi
done
source "${PYTHON_ENV}/bin/activate"

export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}"
export TOKENIZERS_PARALLELISM=false
PYTHON_SITE_PACKAGES=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="${PYTHON_SITE_PACKAGES}/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
cd "${SLURM_SUBMIT_DIR}"
python "${TRAINER}" --train "${TRAIN}" --dev "${DEV}" --encoder "${ENCODER}" --output-dir "${OUTPUT_DIR}" --device cuda "$@"
