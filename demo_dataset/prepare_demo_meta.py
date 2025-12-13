import pandas as pd
from pathlib import Path

# Path to your raw demo CSV
RAW_CSV = Path("demo_dataset/meta_training.csv")     # <-- adjust name if needed
OUT_CSV = Path("demo_dataset/meta_training_new.csv")

def main():
    # ------------------------------------------------------------------
    # 1. Load CSV (semicolon-separated)
    # ------------------------------------------------------------------
    df = pd.read_csv(RAW_CSV, sep=";")

    # Expected columns:
    # image_id ; myelinisation ; doctor_predicted_age ; diagnosis_clean ; meta_class

    # Ensure numeric
    df["doctor_predicted_age"] = df["doctor_predicted_age"].astype(float)
    df["meta_class"] = df["meta_class"].astype(int)

    # ------------------------------------------------------------------
    # 2. Define myelin stage bins and labels
    # ------------------------------------------------------------------
    bins = [0, 4, 9, 12, 24, 36.1]  # age in months
    labels = ["0-4", "5-9", "10-12", "13-24", "25-36"]

    df["myelin_group"] = pd.cut(
        df["doctor_predicted_age"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    # Remove any subjects without a valid group
    df = df[df["myelin_group"].notna()].copy()

    # ------------------------------------------------------------------
    # 3. Convert myelin_group → integer class labels 0–4
    # ------------------------------------------------------------------
    group_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    df["myelin_class"] = df["myelin_group"].map(group_to_idx).astype(int)

    # ------------------------------------------------------------------
    # 4. Keep only the needed columns (clean demo-friendly format)
    # ------------------------------------------------------------------
    df_out = df[[
        "image_id",
        "doctor_predicted_age",
        "myelin_group",
        "myelin_class",
        "meta_class",
    ]].reset_index(drop=True)

    # ------------------------------------------------------------------
    # 5. Save final meta_training.csv for the demo
    # ------------------------------------------------------------------
    df_out.to_csv(OUT_CSV, index=False, sep=";")

    print("Saved processed meta file to:", OUT_CSV)
    print(df_out.head())


if __name__ == "__main__":
    main()
