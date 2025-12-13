#!/bin/bash
#SBATCH --job-name=
#SBATCH --partition=
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=
#SBATCH --error=
#SBATCH --mail-type=
#SBATCH --mail-user=


PYTHON=/home/udelaqui/.conda/envs/myelinage/bin/python
ROOT=/baldig/bioprojects2/uxue/mri_mielyn_age_estimation/MyelinAge

export lightning_data_jakob=$ROOT/data_prepared
export lightning_results_jakob=$ROOT/lightning_results

mkdir -p /baldig/bioprojects2/uxue/mri_mielyn_age_estimation/logs

cd "$ROOT"

echo "Running diagnosis-aware CV evaluation on node: $(hostname)"
echo "Using ROOT: $ROOT"
echo "Using lightning_data_jakob: $lightning_data_jakob"
echo "Using lightning_results_jakob: $lightning_results_jakob"

$PYTHON diagnosis_cv_eval_diag.py
# $PYTHON diagnosis_cv_eval.py

echo "Done."
