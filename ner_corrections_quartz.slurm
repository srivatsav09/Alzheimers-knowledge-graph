#!/bin/bash
#SBATCH --job-name=alz-ner-corrections
#SBATCH --account=r00998
#SBATCH --partition=h100-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=alz-ner-corrections-%j.out
#SBATCH --error=alz-ner-corrections-%j.err

# Does training NER on corrected spans help the whole pipeline? Trains the NER student with and without
# the corrections, then runs NER -> relation model (corrections rounds 1+2, same seed) on the NER dev
# paragraphs and on the 200 judged statements' paragraphs; NER alone on the held-out correction sentences.
# Usage, one job per seed (finished steps are skipped if resubmitted):
#   for s in 675 1 2; do SEEDS=$s sbatch ner_corrections_quartz.slurm; done
# Any arm name other than "baseline" trains on the corrected data under its own name, e.g. after the
# boundary-negatives change to the trainer:
#   for s in 675 1 2; do SEEDS=$s ARMS=boundary sbatch ner_corrections_quartz.slurm; done
set -euo pipefail
DIR="${DIR:-ner_corrections_v1}"
BASE_DATA="${BASE_DATA:-teacher_student/pubmedbert_data_v1}"
LABEL_MAP="${LABEL_MAP:-gliner_broad_label_map.json}"
NER_DEV="${NER_DEV:-alzheimers_ner_dataset_v1/dev.jsonl}"
HELDOUT="${HELDOUT:-corrections_v2/results/heldout_ner.jsonl}"
RELATION_MODELS="${RELATION_MODELS:-models/relation_corrections/corrections_v2}"
SEEDS="${SEEDS:-675 1 2}"
ARMS="${ARMS:-baseline corrected}"
PYTHON_ENV="${PUBMEDBERT_ENV:-/N/slate/${USER}/envs/alz-spacy-scibert}"
module purge
module load gnu/12.2.0
module load python/gpu/3.12.5
cd "${SLURM_SUBMIT_DIR}"
for f in "${DIR}/ner_corrections.train.jsonl" "${DIR}/ner_corrections.test.jsonl" "${BASE_DATA}/train.jsonl" "${BASE_DATA}/dev.jsonl" "${LABEL_MAP}" \
    "${NER_DEV}" "${HELDOUT}" train_pubmedbert_student.py run_pubmedbert_student.py predict_relations.py; do
    [[ -f "$f" ]] || { echo "Missing: $f" >&2; exit 2; }
done
source "${PYTHON_ENV}/bin/activate"
export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}" TOKENIZERS_PARALLELISM=false
SITE=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="${SITE}/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
RESULTS="${DIR}/results"; mkdir -p "${RESULTS}"

# Training data for the corrected arm: the original data plus the correction records (dev unchanged).
DATA="${DIR}/data"; mkdir -p "${DATA}"
if [[ ! -s "${DATA}/train.jsonl" ]]; then
    cat "${BASE_DATA}/train.jsonl" "${DIR}/ner_corrections.train.jsonl" > "${DATA}/train.jsonl.$$"
    mv "${DATA}/train.jsonl.$$" "${DATA}/train.jsonl"
fi
cp -n "${BASE_DATA}/dev.jsonl" "${DATA}/dev.jsonl" 2>/dev/null || true

for seed in ${SEEDS}; do
    for arm in ${ARMS}; do
        MODEL="models/ner_corrections/$(basename "${DIR}")/${arm}_s${seed}"
        data="${DATA}"; [[ "${arm}" == baseline ]] && data="${BASE_DATA}"
        if [[ ! -f "${MODEL}/.done" ]]; then
            echo "== training NER ${arm}, seed ${seed}"
            # Same settings as the frozen v1 student (models/alzheimers_pubmedbert_student_v1).
            python train_pubmedbert_student.py --data-dir "${data}" --label-map "${LABEL_MAP}" --output-dir "${MODEL}" \
                --device cuda --seed "${seed}" --epochs 5 --batch-size 8 --gradient-accumulation-steps 1 \
                --dev-thresholds 0.01,0.02,0.05,0.10,0.20,0.30,0.50,0.80
            touch "${MODEL}/.done"
        fi
        name="${arm}_s${seed}"
        for set in dev:"${NER_DEV}" heldout:"${HELDOUT}" spans:"${DIR}/ner_corrections.test.jsonl"; do
            label="${set%%:*}"; input="${set#*:}"
            if [[ ! -s "${RESULTS}/${name}.${label}.ner.jsonl" ]]; then
                python run_pubmedbert_student.py --model "${MODEL}/model-last" --input "${input}" \
                    --output "${RESULTS}/${name}.${label}.ner.jsonl.tmp" --threshold 0.8 --batch-size 16
                mv "${RESULTS}/${name}.${label}.ner.jsonl.tmp" "${RESULTS}/${name}.${label}.ner.jsonl"
            fi
            [[ "${label}" == spans ]] && continue  # held-out correction sentences: NER only
            if [[ ! -s "${RESULTS}/${name}.${label}.rel.jsonl" ]]; then
                python predict_relations.py --ner-predictions "${RESULTS}/${name}.${label}.ner.jsonl" \
                    --model-dir "${RELATION_MODELS}/corrected_s${seed}/model-best" \
                    --output "${RESULTS}/${name}.${label}.rel.jsonl.tmp" --threshold 0.05 > /dev/null
                mv "${RESULTS}/${name}.${label}.rel.jsonl.tmp" "${RESULTS}/${name}.${label}.rel.jsonl"
            fi
        done
        for f in "${MODEL}"/*.json; do [[ -f "$f" ]] && cp "$f" "${RESULTS}/${name}.$(basename "$f")"; done
    done
done
ls -lh "${RESULTS}"
echo "ALL DONE"
