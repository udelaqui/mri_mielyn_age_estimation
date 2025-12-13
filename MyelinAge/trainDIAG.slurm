#!/bin/bash
#SBATCH --job-name=
#SBATCH --partition=
#SBATCH --array=0-4
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=100:00:00
#SBATCH --output=
#SBATCH --error=
#SBATCH --mail-type=all
#SBATCH --mail-user=

PYTHON=/home/udelaqui/.conda/envs/myelinage/bin/python
ROOT=/baldig/bioprojects2/uxue/mri_mielyn_age_estimation/MyelinAge

export lightning_data_jakob=$ROOT/data_prepared
export lightning_results_jakob=$ROOT/lightning_results

mkdir -p "$lightning_results_jakob"
mkdir -p /baldig/bioprojects2/uxue/mri_mielyn_age_estimation/logs

FOLD=${SLURM_ARRAY_TASK_ID}
echo "Running DIAG-AWARE fold $FOLD"

cd $ROOT/classifier

# -------- CHOOSE EXPERIMENT HERE --------
# Options: SAMPLING_ONLY, COND_ONLY, BOTH
EXP_MODE="BOTH"

if [ "$EXP_MODE" == "SAMPLING_ONLY" ]; then
    EXP_NAME="myelinage_tf_b0_diagSAMPLING_fold${FOLD}_2"
    SAMPLING_LABEL="diagnosis"
    WEIGHT_TYPE="inverse"
    USE_DIAG_COND=0

elif [ "$EXP_MODE" == "COND_ONLY" ]; then
    EXP_NAME="myelinage_tf_b0_diagCOND_fold${FOLD}_2"
    SAMPLING_LABEL="target"
    WEIGHT_TYPE="None"
    USE_DIAG_COND=1

elif [ "$EXP_MODE" == "BOTH" ]; then
    EXP_NAME="myelinage_tf_b0_diagBOTH_fold${FOLD}_2"
    SAMPLING_LABEL="diagnosis"
    WEIGHT_TYPE="inverse"
    USE_DIAG_COND=1

else
    echo "Unknown EXP_MODE: $EXP_MODE"
    exit 1
fi

echo "Mode: $EXP_MODE, exp_name: $EXP_NAME"

$PYTHON lit_trainer_diag.py \
    -p brainage/classify_5_groups \
    -en ${EXP_NAME} \
    -m tf_efficientnet_b0_ns \
    -dim 2 \
    -ti 1 \
    -bs 16 \
    -ep 50 \
    -lr 5e-4 \
    -l ce \
    -f $FOLD \
    -pre 1 \
    --precision 16 \
    --gpus 1 \
    --sampling_label ${SAMPLING_LABEL} \
    --weight_type ${WEIGHT_TYPE} \
    --use_diag_conditioning ${USE_DIAG_COND}

echo "Finished DIAG-AWARE fold $FOLD (mode: $EXP_MODE)"
