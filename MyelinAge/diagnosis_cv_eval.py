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

# Imports from your repo
from classifier.lit_classifier import LitClassifier
from classifier.datasets import NiftiDataset
from classifier.transformations import get_transforms
from classifier.utils import get_meta_df
from libs.utils import flatten

# ---------- CONFIG ----------
N_FOLDS = 5
PROJECT_NAME = "brainage"
TASK_NAME = "classify_5_groups"
EXP_PREFIX = "myelinage_tf_b0_diagSAMPLING_fold"   # exp_name pattern
META_TRAINING_CSV = ROOT / "dataset_info" / "meta_training.csv"
OUT_CSV = ROOT / "diagnosis_eval_cv.csv"
# -----------------------------


def main():
    # Paths from env (same as training)
    data_root = Path(os.environ["lightning_data_jakob"])
    results_root = Path(os.environ["lightning_results_jakob"])

    task_root = data_root / PROJECT_NAME / TASK_NAME

    # Load dataset config & meta.xlsx
    config_path = task_root / "dataset.json"
    meta_xlsx = task_root / "meta.xlsx"

    print(f"Loading config from: {config_path}")
    config = pd.read_json(config_path.open(), typ="series")
    subject_col = config["subject_col"]

    print(f"Loading meta.xlsx from: {meta_xlsx}")
    meta = get_meta_df(meta_xlsx, index_col=subject_col)

    # Load diagnosis meta-training csv (your custom file)
    print(f"Loading diagnosis meta from: {META_TRAINING_CSV}")
    meta_diag = pd.read_csv(META_TRAINING_CSV, sep=";")

    # Align indices: use image_id as index
    meta_diag = meta_diag.set_index("image_id")
    # Ensure all CV subjects exist in meta_diag
    missing = set(meta.index) - set(meta_diag.index)
    if missing:
        print(f"WARNING: {len(missing)} subjects in meta.xlsx not found in meta_training.csv, "
              f"they will have meta_class = NaN. Examples: {list(sorted(missing))[:5]}")

    meta["meta_class"] = meta_diag.reindex(meta.index)["meta_class"].values

    # Optional: map meta_class IDs to human-readable names
    meta_class_names = {
        0: "normal",
        1: "HIE-related",
        2: "hydrocephalus-related",
        3: "hemorrhage-related",
        4: "prematurity-only",
        5: "infection/inflammation",
        6: "malformations/tumors",
    }

    # Storage for per-fold, per-meta-class metrics
    rows = []

    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    for fold in range(N_FOLDS):
        print(f"\n=== Evaluating fold {fold} ===")

        exp_name = f"{EXP_PREFIX}{fold}"
        # We assume version_0; if you reran folds multiple times, adjust here
        run_dir = results_root / PROJECT_NAME / TASK_NAME / exp_name / "version_2"
        ckpt_dir = run_dir / "checkpoints"

        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

        ckpts = sorted(ckpt_dir.glob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"No .ckpt files found in {ckpt_dir}")
        best_ckpt = ckpts[-1]  # last one (or parse best by name if needed)

        print(f"  Loading checkpoint: {best_ckpt}")
        model = LitClassifier.load_from_checkpoint(best_ckpt)
        model.to(device)
        model.eval()

        hparams = model.hparams

        # Build transforms and validation dataset
        from classifier.transformations import get_transforms
        tfs_train, tfs_val = get_transforms(hparams)

        data_dir = data_root / PROJECT_NAME / "data"

        subjects_val = np.array(hparams.subjects_val)
        labels_val = np.array(hparams.labels_val)

        # Diagnostics
        print(f"  #val subjects: {len(subjects_val)} "
              f"(examples: {subjects_val[:5]})")

        dataset_val = NiftiDataset(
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
        )

        loader_val = DataLoader(
            dataset_val,
            batch_size=hparams.batch_size,
            num_workers=4,
            pin_memory=True,
        )

        # Collect predictions
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in loader_val:
                x, y = batch
                x = x.to(device)
                y = y.to(device)

                logits = model(x)
                # For CE loss: logits shape [bs, num_classes], targets are int labels
                if hparams.loss.startswith("mse"):
                    raise RuntimeError("This eval script currently assumes CE loss, not MSE.")

                y_hat = torch.argmax(logits, dim=1)

                all_preds.append(y_hat.cpu().numpy())
                all_targets.append(y.cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_preds)

        # Sanity: align arrays with subject order
        assert len(y_true) == len(subjects_val) == len(y_pred)

        # Attach meta_class for these subjects
        df_fold = pd.DataFrame({
            "subject": subjects_val,
            "y_true": y_true,
            "y_pred": y_pred,
        }).set_index("subject")

        df_fold["meta_class"] = meta.reindex(df_fold.index)["meta_class"].values

        # ---- Overall metrics (fold) ----
        overall_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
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
        for mc in sorted(df_fold["meta_class"].dropna().unique()):
            mc_int = int(mc)
            df_mc = df_fold[df_fold["meta_class"] == mc_int]

            if len(df_mc) == 0:
                continue

            f1_mc = f1_score(df_mc["y_true"], df_mc["y_pred"],
                             average="macro", zero_division=0)
            acc_mc = accuracy_score(df_mc["y_true"], df_mc["y_pred"])
            name = meta_class_names.get(mc_int, f"class_{mc_int}")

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
