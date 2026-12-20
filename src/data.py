
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (FEATURES, HIDDEN_MISSING_COLS, METRICS, MISSING_FLAG, SEED,
                    SPLIT_DIR, TABLES, TARGET, TEST_SIZE)
from load_data import load_dataset


def clean_data(dedupe=True, fix_hidden=True, verbose=False):
    """Return the cleaned DataFrame and a log of what each rule removed.

    dedupe=False and fix_hidden=False exist only for the experiments that
    measure what happens WITHOUT these rules.
    """
    log = []
    df = load_dataset()
    df.index.name = "module_id"          # row number in the original file
    log.append(("loaded", len(df), ""))

    # 1. target -> 0/1
    df[TARGET] = (df[TARGET] == "true").astype(int)

    # 2. explicit missing values
    na = df.isna().any(axis=1)
    df = df[~na]
    log.append(("drop rows with explicit NaN", len(df), f"-{na.sum()}"))

    # 3. impossible rows
    bad_loc = df["loc"] % 1 != 0
    all_ones = (df[METRICS] == 1).all(axis=1)
    df = df[~(bad_loc | all_ones)]
    log.append(("drop impossible rows (loc not integer, all metrics = 1)", len(df),
                f"-{(bad_loc | all_ones).sum()}"))

    # 4. exact duplicates
    if dedupe:
        dup = df.duplicated(subset=METRICS + [TARGET])
        df = df[~dup]
        log.append(("drop exact duplicates", len(df), f"-{dup.sum()}"))

    # 5. hidden missing values
    hidden = (df["n"] == 0) & (df["loc"] > 0)
    df = df.copy()
    if fix_hidden:
        df[MISSING_FLAG] = hidden.astype(int)
        df.loc[hidden, HIDDEN_MISSING_COLS] = np.nan
        log.append(("hidden zeros -> NaN + flag column", len(df), f"{hidden.sum()} rows flagged"))
    else:
        df[MISSING_FLAG] = 0             # column exists but carries no information

    conflicts = df.groupby(METRICS, dropna=False)[TARGET].nunique()
    log.append(("kept: metric combinations with both labels", len(df),
                f"{(conflicts > 1).sum()} groups"))

    log_df = pd.DataFrame(log, columns=["step", "rows_after", "change"])
    if verbose:
        print(log_df.to_string(index=False))
    return df, log_df


def get_split(dedupe=True, fix_hidden=True):
    """Return X_train, X_test, y_train, y_test (stratified, fixed seed).

    Cleaning happens BEFORE the split (it is row-by-row, nothing is learned);
    every statistic (median, mean, std, selected features...) is learned later
    inside the pipeline from the training folds only.
    """
    df, _ = clean_data(dedupe=dedupe, fix_hidden=fix_hidden)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    if dedupe and fix_hidden:            # save ids only for the official split
        pd.Series(X_te.index, name="module_id").to_csv(SPLIT_DIR / "test_ids.csv", index=False)
        pd.Series(X_tr.index, name="module_id").to_csv(SPLIT_DIR / "train_ids.csv", index=False)
    return X_tr, X_te, y_tr, y_te


if __name__ == "__main__":
    df, log_df = clean_data(verbose=True)
    log_df.to_csv(TABLES / "cleaning_log.csv", index=False)
    X_tr, X_te, y_tr, y_te = get_split()
    print(f"\nFinal dataset: {len(df)} modules, {len(FEATURES)} input features, "
          f"defect rate {df[TARGET].mean():.1%}")
    print(f"Train: {len(X_tr)} ({y_tr.mean():.1%} defects)  |  Test: {len(X_te)} ({y_te.mean():.1%} defects)")
    print(f"Missing values left for the pipeline to impute (train): {int(X_tr.isna().sum().sum())} cells "
          f"in {int(X_tr.isna().any(axis=1).sum())} rows")
    print(f"Split ids saved in {SPLIT_DIR}")
