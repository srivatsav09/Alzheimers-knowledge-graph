#!/bin/bash
#SBATCH --job-name=alz-rel-corrections
#SBATCH --account=r00998
#SBATCH --partition=h100-single
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=alz-rel-corrections-%j.out
#SBATCH --error=alz-rel-corrections-%j.err

# Does training on corrected mistakes help? Trains the relation student with and without the corrections,
# 3 seeds each, then predicts with all 6 models on the same evaluation sets.
# Usage: sbatch relation_corrections_quartz.slurm        (finished steps are skipped if resubmitted)
# Round 2 (corrected arm only, both rounds of corrections; compare with round-1 baseline models):
#   DIR=corrections_v2 ARMS=corrected CORRECTIONS="corrections_v1/corrections.train.jsonl corrections_v2/corrections.train.jsonl" sbatch relation_corrections_quartz.slurm
set -euo pipefail
DIR="${DIR:-corrections_v1}"
RELEASE="${RELEASE:-kg_release/v2_year2021}"
TEACHER="${TEACHER:-relation_teacher/qwen32b_v2_train.filtered.jsonl}"
REFERENCE="${REFERENCE:-relation_reference/train_relations_silver_v1.filtered.jsonl}"
DEV="${DEV:-relation_dev/dev_relations_silver_v1.jsonl}"
ENCODER="${ENCODER:-models/alzheimers_pubmedbert_student_v1/model-last/encoder}"
SEEDS="${SEEDS:-675 1 2}"
ARMS="${ARMS:-baseline corrected}"
# Correction files added to the "corrected" arm (space-separated), e.g. both rounds:
#   CORRECTIONS="corrections_v1/corrections.train.jsonl corrections_v2/corrections.train.jsonl"
CORRECTIONS="${CORRECTIONS:-${DIR}/corrections.train.jsonl}"
PYTHON_ENV="${PUBMEDBERT_ENV:-/N/slate/${USER}/envs/alz-spacy-scibert}"
module purge
module load gnu/12.2.0
module load python/gpu/3.12.5
cd "${SLURM_SUBMIT_DIR}"
for f in ${CORRECTIONS} "${RELEASE}/ner_predictions.jsonl" "${RELEASE}/alzheimers_kg.audit_sample.csv" \
    "${TEACHER}" "${REFERENCE}" "${DEV}" "${ENCODER}/config.json" train_relation_student.py predict_relations.py; do
    [[ -f "$f" ]] || { echo "Missing: $f" >&2; exit 2; }
done
source "${PYTHON_ENV}/bin/activate"
export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}" TOKENIZERS_PARALLELISM=false
SITE=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="${SITE}/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
RESULTS="${DIR}/results"; mkdir -p "${RESULTS}"

# The 200 judged statements' paragraphs, held out of training: what do the new models say about them?
python - "${RELEASE}" "${RESULTS}/heldout_ner.jsonl" <<'PY'
import csv, json, os, sys
release, out = sys.argv[1], sys.argv[2]
with open(f"{release}/alzheimers_kg.audit_sample.csv", encoding="utf-8-sig", newline="") as f:
    ids = {row["paragraph_id"] for row in csv.DictReader(f)}
kept = 0
with open(f"{release}/ner_predictions.jsonl", encoding="utf-8") as src, open(f"{out}.{os.getpid()}.tmp", "w", encoding="utf-8") as dst:
    for line in src:
        if line.strip() and json.loads(line)["paragraph_id"] in ids:
            dst.write(line); kept += 1
os.replace(f"{out}.{os.getpid()}.tmp", out)  # atomic: parallel jobs (one per seed) never see a half-written file
print(f"held-out paragraphs: {kept}/{len(ids)}")
PY

for seed in ${SEEDS}; do
    for arm in ${ARMS}; do
        # Round 1 kept the old folder names; later rounds get their own (e.g. corrections_v2/corrected_s1).
        MODEL="models/relation_corrections/${arm}_s${seed}"
        [[ "${DIR}" != corrections_v1 ]] && MODEL="models/relation_corrections/$(basename "${DIR}")/${arm}_s${seed}"
        EXTRA=()
        if [[ "${arm}" == corrected ]]; then for c in ${CORRECTIONS}; do EXTRA+=(--reference-train "$c"); done; fi
        if [[ ! -f "${MODEL}/relation_training_report.json" ]]; then
            echo "== training ${arm}, seed ${seed}"
            python train_relation_student.py --train "${TEACHER}" --dev "${DEV}" --encoder "${ENCODER}" --output-dir "${MODEL}" \
                --device cuda --seed "${seed}" --reference-weight 5 --reference-train "${REFERENCE}" "${EXTRA[@]}"
        fi
        cp "${MODEL}/relation_training_report.json" "${RESULTS}/${arm}_s${seed}.report.json"
        for set in heldout_ner:"${RESULTS}/heldout_ner.jsonl" dev:audit_v2/dev_ner_08.jsonl \
                   bc5cdr:benchmarks/bc5cdr/gold_entities.jsonl biored:benchmarks/biored/gold_entities.jsonl; do
            name="${set%%:*}"; input="${set#*:}"
            [[ -f "${input}" ]] || { echo "skipping ${name}: ${input} not found" >&2; continue; }
            [[ -s "${RESULTS}/${arm}_s${seed}.${name}.jsonl" ]] && continue  # already predicted
            python predict_relations.py --ner-predictions "${input}" --model-dir "${MODEL}/model-best" \
                --output "${RESULTS}/${arm}_s${seed}.${name}.jsonl" --threshold 0.05 > /dev/null
        done
    done
done
ls -lh "${RESULTS}"
echo "ALL DONE"
