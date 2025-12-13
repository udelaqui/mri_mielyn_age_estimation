import pandas as pd
from pathlib import Path

# ------------- PATHS -------------
# Your metadata CSV
raw_meta = Path("MyelinAge/dataset_info/meta_cleaned.csv").expanduser()

# Where MyelinAge expects meta.xlsx
out_dir = Path("MyelinAge/data_prepared/brainage/classify_5_groups").expanduser()
out_dir.mkdir(parents=True, exist_ok=True)

print(f"Reading meta from: {raw_meta}")

# ------------- 1) LOAD META ROBUSTLY -------------
# Use sep=None + engine="python" so pandas auto-detects delimiter
# This avoids "Expected 1 fields in line X, saw Y" errors.
meta = pd.read_csv(raw_meta, sep=None, engine="python")

print("Columns in meta.csv:")
print(list(meta.columns))

# ------------- 2) STANDARDIZE COLUMN NAMES -------------

# Adjust these mappings to your actual CSV column names:
#   'ID'            -> subject id
#   'myelin_age'    -> age in months
meta = meta.rename(columns={
    "ID": "image_id",
    "myelin_age": "doctor_predicted_age",
})

if "image_id" not in meta.columns:
    raise ValueError(
        "Column 'image_id' not found in meta.csv. "
        "Edit the rename() mapping to map your ID column to 'image_id'."
    )

if "doctor_predicted_age" not in meta.columns:
    raise ValueError(
        "Column 'doctor_predicted_age' not found in meta.csv. "
        "Edit the rename() mapping to map your age column to 'doctor_predicted_age'."
    )

# Make sure subject_id is string for matching folder names
meta["image_id"] = meta["image_id"].astype(str)

# --------- OPTIONAL: adjust ID format to match folder names ----------
# For example, if your folders are s0001, s0002, ... but the CSV has 1, 2, ...
# uncomment and adapt this:
# meta["subject_id"] = meta["subject_id"].apply(
#     lambda x: f"s{int(x):04d}"        # 1 -> "s0001"
# )

# ------------- 3) FILTER TO SUBJECTS THAT HAVE IMAGES -------------
# IMPORTANT: lit_trainer expects subjects directly under .../brainage/data/,
# NOT .../brainage/data/train/.
data_root = Path("MyelinAge/data_prepared/brainage/data").expanduser()
data_root.mkdir(parents=True, exist_ok=True)

existing = {p.name for p in data_root.iterdir() if p.is_dir()}
print(f"Found {len(existing)} subject folders in {data_root}")

meta = meta[meta["image_id"].isin(existing)].copy()
print(f"{len(meta)} subjects remain after filtering to those with images.")

# ------------- 4) CREATE 5 MYELIN GROUPS -------------
bins = [0, 4, 9, 12, 24, 36.1]  # months
labels = ["0-4", "5-9", "10-12", "13-24", "25-36"]

meta["doctor_predicted_age"] = meta["doctor_predicted_age"].astype(float)
meta["myelin_group"] = pd.cut(
    meta["doctor_predicted_age"],
    bins=bins,
    labels=labels,
    include_lowest=True,
)

# Drop subjects without a valid group
meta = meta[meta["myelin_group"].notna()].copy()

print("Example rows:")
print(meta[["image_id", "doctor_predicted_age", "myelin_group"]].head())

# ------------- 5) SAVE AS EXCEL FOR lit_trainer.py -------------
out_file = out_dir / "meta.xlsx"
meta.to_excel(out_file, index=False)
print("Wrote:", out_file)
