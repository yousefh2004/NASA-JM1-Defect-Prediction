
import pandas as pd

from src.load_data import load_dataset


def analyze_distributions():
    df = load_dataset()
    feature_columns = df.columns.drop("defects")

    results = []

    for column in feature_columns:
        series = df[column].dropna()

        skewness = series.skew()

        if skewness > 1:
            distribution = "Highly right-skewed"
        elif skewness > 0.5:
            distribution = "Moderately right-skewed"
        elif skewness < -1:
            distribution = "Highly left-skewed"
        elif skewness < -0.5:
            distribution = "Moderately left-skewed"
        else:
            distribution = "Approximately symmetric"

        results.append({
            "Feature": column,
            "Mean": series.mean(),
            "Median": series.median(),
            "Std": series.std(),
            "Skewness": skewness,
            "Distribution": distribution,
            "Zero %": (series == 0).mean() * 100,
            "Q1": series.quantile(0.25),
            "Q3": series.quantile(0.75),
            "Min": series.min(),
            "Max": series.max()
        })

    results_df = pd.DataFrame(results)

    print("=" * 100)
    print("FEATURE DISTRIBUTION ANALYSIS")
    print("=" * 100)

    for _, row in results_df.iterrows():
        print(f"\nFeature: {row['Feature']}")
        print(f"  Mean:         {row['Mean']:.4f}")
        print(f"  Median:       {row['Median']:.4f}")
        print(f"  Std:          {row['Std']:.4f}")
        print(f"  Skewness:     {row['Skewness']:.4f}")
        print(f"  Distribution: {row['Distribution']}")
        print(f"  Zero values:  {row['Zero %']:.2f}%")
        print(f"  Q1:           {row['Q1']:.4f}")
        print(f"  Q3:           {row['Q3']:.4f}")
        print(f"  Min:          {row['Min']:.4f}")
        print(f"  Max:          {row['Max']:.4f}")

    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETED")
    print("=" * 100)


if __name__ == "__main__":
    analyze_distributions()
