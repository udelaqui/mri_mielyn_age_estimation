import pandas as pd
import matplotlib.pyplot as plt


def pie_with_legend(df, column, top_n=None, show_pct=False):
    """
    Plots a pie chart with a legend instead of labels inside the chart.
    Optionally limits to top_n categories.
    """
    counts = df[column].value_counts()

    # Reduce long-tail categories
    if top_n is not None and len(counts) > top_n:
        top_counts = counts.iloc[:top_n]
        others = counts.iloc[top_n:].sum()
        counts = pd.concat([top_counts, pd.Series({"Other": others})])

    # autopct format if desired
    autopct = "%1.1f%%" if show_pct else None

    fig, ax = plt.subplots(figsize=(10, 8))

    # Handle return values based on autopct
    if autopct is None:
        wedges, texts = ax.pie(
            counts,
            labels=None,
            autopct=None,
            startangle=90,
            counterclock=False
        )
    else:
        wedges, texts, autotexts = ax.pie(
            counts,
            labels=None,
            autopct=autopct,
            startangle=90,
            counterclock=False
        )

    # Add legend on the right
    ax.legend(
        wedges,
        counts.index,
        title=column,
        loc="center left",
        bbox_to_anchor=(1, 0.5)
    )

    ax.set_title(f"Distribution of {column}")

    plt.tight_layout()
    plt.savefig(f"{column}_pie_legend.png", dpi=300)
    plt.show()


def main():
    df = pd.read_excel("data_prepared/brainage/classify_5_groups/meta_diag.xlsx")

    # diagnosis_clean: many categories → show top 30
    pie_with_legend(df, "diagnosis_clean", top_n=20, show_pct=False)

    # meta_class: few categories → show all
    pie_with_legend(df, "meta_class", show_pct=False)


if __name__ == "__main__":
    main()


