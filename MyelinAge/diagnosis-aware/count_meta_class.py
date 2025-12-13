import pandas as pd

df = pd.read_excel("data_prepared/brainage/classify_5_groups/meta_diag.xlsx")
print(df["meta_class"].value_counts())
