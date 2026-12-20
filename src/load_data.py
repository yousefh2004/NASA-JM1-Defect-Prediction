from pathlib import Path

from scipy.io import arff
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "jm1.arff"


def load_dataset(file_path=DATA_PATH):
    data, metadata = arff.loadarff(file_path)

    df = pd.DataFrame(data)

    # Decode the target column from bytes to strings
    df["defects"] = df["defects"].str.decode("utf-8")

    return df


if __name__ == "__main__":
    df = load_dataset()

    print("Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nTarget distribution:")
    print(df["defects"].value_counts())
