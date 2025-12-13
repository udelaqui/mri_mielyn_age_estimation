import pandas as pd

# ----------------------------------------------------------
# 1) Load your cleaned metadata
# ----------------------------------------------------------
df = pd.read_csv("dataset_info/meta_cleaned.csv", sep=";")

# ----------------------------------------------------------
# 2) Remove delayed myelination cases (keep only "normal")
# ----------------------------------------------------------
df = df[df["myelinisation"].str.lower() == "normal"].copy()

# ----------------------------------------------------------
# 3) Define meta-class mapping
# ----------------------------------------------------------
def map_diagnosis_to_metaclass(dx: str) -> int:
    dx = dx.lower().strip()

    # 0 - Normal
    if dx == "normal":
        return 0

    # 1 - HIE-related
    if "hypoxic ischemic encephalopathy" in dx:
        return 1

    # 2 - Hydrocephalus-related
    if "hydrocephalus" in dx:
        return 2

    # 3 - Hemorrhage-related
    hemorrhage_keywords = ["hemorrhage", "hygroma", "hematoma"]
    if any(k in dx for k in hemorrhage_keywords):
        return 3

    # 4 - Prematurity-only (not mixed with HIE/hydrocephalus/hemorrhage)
    if dx.startswith("premature"):
        if not any(k in dx for k in ["hypoxic ischemic", "hydrocephalus", "hemorrhage", "hygroma"]):
            return 4

    # 5 - Infection/Inflammation
    infection_keywords = ["meningitis", "congenital cmv", "cmv", "edema", "encephalopathy"]
    if any(k in dx for k in infection_keywords):
        return 5

    # 6 - Malformations / Tumors / Structural anomalies (default)
    return 6

# ----------------------------------------------------------
# 4) Apply meta-class mapping
# ----------------------------------------------------------
df["meta_class"] = df["diagnosis_clean"].apply(map_diagnosis_to_metaclass)

# ----------------------------------------------------------
# 5) Keep only essential training columns
# ----------------------------------------------------------
df_training = df[[
    "image_id",
    "myelinisation",
    "doctor_predicted_age",
    "diagnosis_clean",
    "meta_class"
]].copy()

# ----------------------------------------------------------
# 6) Save final training metadata CSV
# ----------------------------------------------------------
output_path = "dataset_info/meta_training.csv"
df_training.to_csv(output_path, sep=";", index=False)

print(f"Saved training CSV → {output_path}")
