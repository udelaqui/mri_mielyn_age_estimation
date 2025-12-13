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

# -----------------------------
# CROSS-VALIDATION FOLD
# -----------------------------
FOLD=${SLURM_ARRAY_TASK_ID}   # 0,1,2,3,4 automatically

echo "Running fold $FOLD"

# -----------------------------
# RUN TRAINING
# -----------------------------

cd $ROOT/classifier

$PYTHON lit_trainer.py \
    -p brainage/classify_5_groups \
    -en myelinage_tf_b0_fold${FOLD} \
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
    --gpus 1

echo "Finished fold $FOLD"



