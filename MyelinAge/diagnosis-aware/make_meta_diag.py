import pandas as pd

# 1) Load your original meta
meta = pd.read_excel("data_prepared/brainage/classify_5_groups/meta.xlsx")

# 2) Define mapping from diagnosis_clean → meta-class
def diagnosis_to_meta_class(diag: str) -> int:
    """
    Map a cleaned diagnosis string (diagnosis_clean) to a meta-class:
      0: normal
      1: HIE-related
      2: hydrocephalus-related
      3: hemorrhage-related
      4: prematurity-only
      5: infection / inflammation
      6: malformations / tumors / other
    """
    if pd.isna(diag):
        return 6  # treat unknown as "other"

    d = str(diag).strip().lower()

    # 0. Normal
    if d == "normal":
        return 0

    # 1. HIE-related
    # covers:
    #   hypoxic ischemic encephalopathy
    #   hypoxic ischemic encephalopathy + edema
    #   premature + hypoxic ischemic encephalopathy
    if "hypoxic ischemic encephalopathy" in d:
        return 1

    # 2. Hydrocephalus-related
    # covers:
    #   hydrocephalus
    #   premature + pvl + hydrocephalus
    #   cerebral atrophy + hydrocephalus
    if "hydrocephalus" in d:
        return 2

    # 3. Hemorrhage-related
    # covers:
    #   intracerebral hemorrhage
    #   subdural hemorrhage
    #   subarachnoid hemorrhage
    #   intraventricular hemorrhage
    #   subdural hygroma (grouped here)
    if "hemorrhage" in d or "hygroma" in d:
        return 3

    # 4. Prematurity-only (non-overlapping)
    # At this point we already caught:
    #   premature + HIE         -> 1
    #   premature + hydrocephalus -> 2
    #   premature + hemorrhage  -> 3
    # So any remaining 'premature' is "prematurity-only" (incl. +pvl, +infarct, etc.)
    if "premature" in d:
        return 4

    # 5. Infection / inflammation
    # covers:
    #   meningitis
    #   congenital cmv / cmv
    #   edema
    #   encephalopathy (biliribun)
    if any(k in d for k in ["meningitis", "cmv", "edema", "encephalopathy"]):
        return 5

    # 6. Everything else: malformations / tumors / atrophy / etc.
    return 6


# 3) Apply mapping on the cleaned column
meta["meta_class"] = meta["diagnosis_clean"].apply(diagnosis_to_meta_class)

# 4) Optional: sanity check
print("Any NaN meta_class? ->", meta["meta_class"].isna().sum())
print(meta["meta_class"].value_counts().sort_index())

# 5) Save as a separate file
meta.to_excel("meta_diag.xlsx", index=False)
print("Saved meta_diag.xlsx")

