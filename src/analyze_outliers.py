
from src.load_data import load_dataset


def analyze_outliers():
    df = load_dataset()

    feature_columns = df.columns.drop("defects")

    print("=" * 60)
    print("OUTLIER ANALYSIS USING IQR")
    print("=" * 60)

    results = []

    for column in feature_columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        results.append({
            "Feature": column,
            "Lower Bound": lower_bound,
            "Upper Bound": upper_bound,
            "Outlier Count": len(outliers),
            "Outlier Percentage": len(outliers) / len(df) * 100
        })

    results_df = (
        __import__("pandas")
        .DataFrame(results)
        .sort_values("Outlier Count", ascending=False)
    )

    print(results_df.to_string(index=False))


if __name__ == "__main__":
    analyze_outliers()
