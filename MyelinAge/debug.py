import numpy as np
import pandas as pd
from pathlib import Path
import torch

from classifier.lit_classifier_diag import LitClassifierDiag

ROOT = Path("/baldig/bioprojects2/uxue/mri_mielyn_age_estimation/MyelinAge")
data_root    = ROOT / "data_prepared"
results_root = ROOT / "lightning_results"
PROJECT_NAME = "brainage"
TASK_NAME    = "classify_5_groups"
EXP_PREFIX   = "myelinage_tf_b0_diagSAMPLING_fold"
FOLD         = 0  # try 0,1,2,...

# 1) meta_diag used during training (under data_prepared)
meta_diag_path = data_root / PROJECT_NAME / TASK_NAME / "meta_diag.xlsx"
meta_diag = pd.read_excel(meta_diag_path).set_index("image_id")

print("meta_diag.xlsx value_counts(meta_class):")
print(meta_diag["meta_class"].value_counts().sort_index())
print()

# 2) diag labels saved into checkpoint
run_dir  = results_root / PROJECT_NAME / TASK_NAME / f"{EXP_PREFIX}{FOLD}_2" / "version_0"
ckpt_dir = run_dir / "checkpoints"
ckpt     = sorted(ckpt_dir.glob("*.ckpt"))[-1]

model = LitClassifierDiag.load_from_checkpoint(ckpt, map_location="cpu")
hparams = model.hparams

subjects_val = np.array(hparams.subjects_val)
diag_val     = np.array(hparams.diag_labels_val)

print("From hparams.diag_labels_val (VAL subset):")
unique_diag, counts_diag = np.unique(diag_val, return_counts=True)
for u, c in zip(unique_diag, counts_diag):
    print(f"  meta_class {int(u)}: n={c}")

print("\nmeta_class distribution in meta_diag for VAL subjects only:")
print(meta_diag.loc[subjects_val, "meta_class"].value_counts().sort_index())
