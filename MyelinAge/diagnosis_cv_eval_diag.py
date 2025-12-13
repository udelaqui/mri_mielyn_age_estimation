import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score

# --- Make sure we can import project modules ---
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Imports from your repo (DIAG versions)
from classifier.lit_classifier_diag import LitClassifierDiag
from classifier.datasets_diag import NiftiDatasetDiag
from classifier.transformations import get_transforms

# ---------- CONFIG ----------
N_FOLDS = 5
PROJECT_NAME = "brainage"
TASK_NAME   = "classify_5_groups"

# Choose one depending on which experiment you evaluate:
#  - myelinage_tf_b0_diagSAMPLING_fold{fold}
#  - myelinage_tf_b0_diagCOND_fold{fold}
#  - myelinage_tf_b0_diagBOTH_fold{fold}
EXP_PREFIX  = "myelinage_tf_b0_diagBOTH_fold"

OUT_CSV     = ROOT / "diagnosis_eval_cv_diagBOTH_2.csv"
# -----------------------------


def main():
    # Paths from env (same as training)
    data_root    = Path(os.environ["lightning_data_jakob"])
    results_root = Path(os.environ["lightning_results_jakob"])

    # Meta-class names (for pretty printing)
    meta_class_names = {
        0: "normal",
        1: "HIE-related",
        2: "hydrocephalus-related",
        3: "hemorrhage-related",
        4: "prematurity-only",
        5: "infection/inflammation",
        6: "malformations/tumors",
    }

    rows = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dir = data_root / PROJECT_NAME / "data"

    for fold in range(N_FOLDS):
        print(f"\n=== Evaluating fold {fold} ===")

        exp_name = f"{EXP_PREFIX}{fold}_2"
        run_dir  = results_root / PROJECT_NAME / TASK_NAME / exp_name / "version_0"
        ckpt_dir = run_dir / "checkpoints"

        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

        ckpts = sorted(ckpt_dir.glob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"No .ckpt files found in {ckpt_dir}")
        best_ckpt = ckpts[-1]  # last one (or parse by metric if you want)

        print(f"  Loading checkpoint: {best_ckpt}")
        model: LitClassifierDiag = LitClassifierDiag.load_from_checkpoint(best_ckpt, map_location=device)
        model.to(device)
        model.eval()

        hparams = model.hparams

        # Build transforms (same as training)
        tfs_train, tfs_val = get_transforms(hparams)

        # Subjects / labels / diagnosis for this fold from hparams
        subjects_val = np.array(hparams.subjects_val)
        labels_val   = np.array(hparams.labels_val)

        if not hasattr(hparams, "diag_labels_val"):
            raise RuntimeError("hparams.diag_labels_val not found – was this run with lit_trainer_diag.py?")
        diag_val = np.array(hparams.diag_labels_val)

        assert len(subjects_val) == len(labels_val) == len(diag_val)

        print(f"  #val subjects: {len(subjects_val)} "
              f"(examples: {subjects_val[:5]})")

        # Diagnosis-aware dataset: returns (x, y, diag)
        dataset_val = NiftiDatasetDiag(
            data_dir,
            subjects_val,
            labels_val,
            transform=tfs_val,
            dim=hparams.dim,
            nr_slices=hparams.nr_slices,
            multi_orientation=hparams.multi_orientation,
            crop_size=hparams.crop_size,
            slice_subset=hparams.slice_subset,
            img_files=hparams.img_files,
            loss=hparams.loss,
            nr_classes=hparams.nr_classes,
            deterministic=True,
            tiles=hparams.tiles,
            tiles_subsample=hparams.tiles_subsample,
            tiles_start=hparams.tiles_start,
            zoom=hparams.zoom,
            slice_orientation=hparams.slice_orientation,
            unpack_to_npy=hparams.unpack_to_npy,
            diag_labels=diag_val,
        )

        loader_val = DataLoader(
            dataset_val,
            batch_size=hparams.batch_size,
            num_workers=4,
            pin_memory=True,
        )

        all_preds   = []
        all_targets = []
        all_diag    = []

        use_diag_conditioning = bool(getattr(hparams, "use_diag_conditioning", False))
        print(f"  use_diag_conditioning from hparams: {use_diag_conditioning}")

        with torch.no_grad():
            for batch in loader_val:
                # NiftiDatasetDiag returns (x, y, diag)
                x, y, diag = batch
                x    = x.to(device)
                y    = y.to(device)
                diag = diag.to(device)

                if hparams.loss.startswith("mse"):
                    raise RuntimeError("This eval script currently assumes CE loss, not MSE.")

                # Reproduce what test_step does: backbone + optional diag conditioning
                logits = model.backbone(x)  # [bs, num_classes]
                # For CE, no need to slice [:, 0]

                if use_diag_conditioning:
                    # Use the same helper as in training
                    logits = model._apply_diag_conditioning(logits, diag)

                y_hat = torch.argmax(logits, dim=1)

                all_preds.append(y_hat.cpu().numpy())
                all_targets.append(y.cpu().numpy())
                all_diag.append(diag.cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_preds)
        diag_all = np.concatenate(all_diag)

        assert len(y_true) == len(subjects_val) == len(y_pred) == len(diag_all)

        df_fold = pd.DataFrame({
            "subject": subjects_val,
            "y_true":  y_true,
            "y_pred":  y_pred,
            "meta_class": diag_all,
        }).set_index("subject")

        # ---- Overall metrics (fold) ----
        overall_f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
        overall_acc = accuracy_score(y_true, y_pred)

        rows.append({
            "fold": fold,
            "meta_class": -1,
            "meta_name": "ALL",
            "n_subjects": len(df_fold),
            "f1_macro": overall_f1,
            "accuracy": overall_acc,
        })

        print(f"  Fold {fold} overall: F1_macro={overall_f1:.3f}, acc={overall_acc:.3f}")

        # ---- Per meta-class metrics ----
        for mc in sorted(np.unique(diag_all)):
            mc_int = int(mc)
            df_mc = df_fold[df_fold["meta_class"] == mc_int]
            if len(df_mc) == 0:
                continue

            f1_mc  = f1_score(df_mc["y_true"], df_mc["y_pred"],
                              average="macro", zero_division=0)
            acc_mc = accuracy_score(df_mc["y_true"], df_mc["y_pred"])
            name   = meta_class_names.get(mc_int, f"class_{mc_int}")

            rows.append({
                "fold": fold,
                "meta_class": mc_int,
                "meta_name": name,
                "n_subjects": len(df_mc),
                "f1_macro": f1_mc,
                "accuracy": acc_mc,
            })

            print(f"    meta_class {mc_int} ({name}): "
                  f"n={len(df_mc)}, F1_macro={f1_mc:.3f}, acc={acc_mc:.3f}")

    # Save all rows to CSV
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nSaved diagnosis-aware CV metrics to: {OUT_CSV}")

    # Also print simple summary: mean over folds per meta_class
    print("\nMean ± std across folds per meta_class:")
    summary = (df_out[df_out["meta_class"] >= 0]
               .groupby(["meta_class", "meta_name"])
               [["f1_macro", "accuracy"]]
               .agg(["mean", "std"]))
    print(summary)


if __name__ == "__main__":
    main()
