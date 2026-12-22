
import pandas as pd

from src.load_data import load_dataset


def analyze_correlation():
    df = load_dataset()

    feature_columns = df.columns.drop("defects")

    # Encode the binary target
    df["defects_encoded"] = df["defects"].map({
        "false": 0,
        "true": 1
    })

    # Calculate correlation matrices
    pearson_corr = df[feature_columns].corr(method="pearson")
    spearman_corr = df[feature_columns].corr(method="spearman")

    # Find the strongest feature pairs
    pairs = []

    for i in range(len(feature_columns)):
        for j in range(i + 1, len(feature_columns)):
            feature_a = feature_columns[i]
            feature_b = feature_columns[j]

            pairs.append({
                "Feature 1": feature_a,
                "Feature 2": feature_b,
                "Pearson": pearson_corr.loc[feature_a, feature_b],
                "Spearman": spearman_corr.loc[feature_a, feature_b]
            })

    pairs_df = pd.DataFrame(pairs)

    pairs_df["Absolute Pearson"] = pairs_df["Pearson"].abs()

    pairs_df = pairs_df.sort_values(
        "Absolute Pearson",
        ascending=False
    )

    # Correlation with target
    target_pearson = df[feature_columns].corrwith(
        df["defects_encoded"],
        method="pearson"
    )

    target_spearman = df[feature_columns].corrwith(
        df["defects_encoded"],
        method="spearman"
    )

    target_results = pd.DataFrame({
        "Feature": feature_columns,
        "Pearson": target_pearson.values,
        "Spearman": target_spearman.values
    })

    target_results["Absolute Pearson"] = (
        target_results["Pearson"].abs()
    )

    target_results = target_results.sort_values(
        "Absolute Pearson",
        ascending=False
    )

    # Display results
    print("=" * 80)
    print("TOP 20 FEATURE CORRELATIONS")
    print("=" * 80)

    print(
        pairs_df.head(20).drop(
            columns=["Absolute Pearson"]
        ).to_string(index=False)
    )

    print("\n" + "=" * 80)
    print("FEATURE CORRELATION WITH DEFECTS")
    print("=" * 80)

    print(
        target_results.drop(
            columns=["Absolute Pearson"]
        ).to_string(index=False)
    )

    print("\nAnalysis completed successfully!")


if __name__ == "__main__":
    analyze_correlation()
