import pandas as pd
from pathlib import Path
import glob

# -----------------------------
# CONFIG
# -----------------------------
ROOT = Path("/baldig/bioprojects2/uxue/mri_mielyn_age_estimation/MyelinAge")
RESULTS_ROOT = ROOT / "lightning_results" / "brainage" / "classify_5_groups"

EXP_PREFIX = "myelinage_tf_b0_diagSAMPLING_fold"   # matches your SLURM exp_name
FOLDS = [0, 1, 2, 3, 4]

OUT_CSV = ROOT / "cv_summary_diagSAMPLING_v4.csv"

# metrics we *try* to extract if present
VAL_METRICS = [
    "f1/val",
    "loss/val",
    "misc_val/accuracy",
    "misc_val/sensitivity",
    "misc_val/precision",
]


def find_metrics_csv(exp_dir: Path) -> Path:
    """
    Find metrics.csv under lightning_results/.../exp_name/version_*/metrics.csv.
    If multiple versions exist, take the highest version number.
    """
    pattern = str(exp_dir / "version_*" / "metrics.csv")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No metrics.csv found under {exp_dir}")
    # last one is highest version
    return Path(matches[-1])


def summarize_fold(fold: int):
    exp_name = f"{EXP_PREFIX}{fold}"
    exp_dir = RESULTS_ROOT / exp_name

    metrics_path = find_metrics_csv(exp_dir)
    print(f"[Fold {fold}] Using metrics file: {metrics_path}")

    df = pd.read_csv(metrics_path)

    # Filter to rows that actually have validation metrics
    val_mask = df[VAL_METRICS].notna().any(axis=1)
    val_df = df[val_mask].copy()
    if val_df.empty:
        raise RuntimeError(f"No validation metrics found in {metrics_path}")

    # Use best epoch by highest f1/val if it exists, otherwise lowest loss/val
    if "f1/val" in val_df.columns and val_df["f1/val"].notna().any():
        best_idx = val_df["f1/val"].idxmax()
        criterion = "f1/val"
    else:
        best_idx = val_df["loss/val"].idxmin()
        criterion = "loss/val"

    best_row = val_df.loc[best_idx]

    summary = {
        "fold": fold,
        "epoch": int(best_row["epoch"]) if "epoch" in best_row else None,
        "criterion": criterion,
    }

    for m in VAL_METRICS:
        summary[m] = float(best_row[m]) if m in best_row and pd.notna(best_row[m]) else None

    return summary


def main():
    all_summaries = []
    for f in FOLDS:
        try:
            s = summarize_fold(f)
            all_summaries.append(s)
        except Exception as e:
            print(f"[Fold {f}] ERROR: {e}")

    if not all_summaries:
        print("No fold summaries created. Check that training finished and metrics.csv exist.")
        return

    df = pd.DataFrame(all_summaries)
    print("\nPer-fold best validation metrics:")
    print(df.to_string(index=False))

    # Simple overall averages (ignore NaNs)
    print("\nMean ± std over folds (for numeric metrics):")
    means = df.mean(numeric_only=True)
    stds = df.std(numeric_only=True)
    summary_table = pd.concat([means, stds], axis=1)
    summary_table.columns = ["mean", "std"]
    print(summary_table)

    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved per-fold summary table to: {OUT_CSV}")


if __name__ == "__main__":
    main()
