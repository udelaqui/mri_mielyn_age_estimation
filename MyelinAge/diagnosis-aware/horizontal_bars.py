import pandas as pd
import matplotlib.pyplot as plt

def plot_category_counts(df, column, top_n=None):
    """
    Plots a clean horizontal bar chart for a categorical column.
    If top_n is given, shows only the top categories.
    """
    counts = df[column].value_counts()

    # If many categories → keep only top N and group the rest as "Other"
    if top_n is not None and len(counts) > top_n:
        top_counts = counts.iloc[:top_n]
        others = counts.iloc[top_n:].sum()
        counts = pd.concat([top_counts, pd.Series({"Other": others})])

    plt.figure(figsize=(10, 6))
    counts.sort_values().plot(kind="barh")

    plt.title(f"Distribution of {column}")
    plt.xlabel("Count")
    plt.ylabel(column)
    plt.tight_layout()

    plt.savefig(f"{column}_bar.png", dpi=300)
    plt.show()


def main():
    df = pd.read_excel("data_prepared/brainage/classify_5_groups/meta_diag.xlsx")  # update path if needed

    # diagnosis_clean has many categories → show top 10
    plot_category_counts(df, "diagnosis_clean", top_n=10)

    # meta_class has very few categories → show all
    plot_category_counts(df, "meta_class")


if __name__ == "__main__":
    main()
