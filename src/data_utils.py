from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, train_test_split

from config import FEATURE_DESCRIPTIONS, TP6Config


def load_diabetes_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    ds_scaled = load_diabetes(as_frame=True, scaled=True)
    ds_unscaled = load_diabetes(as_frame=True, scaled=False)
    return ds_scaled.frame.copy(), ds_unscaled.frame.copy()


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    desc = df.describe(percentiles=[0.25, 0.50, 0.75]).T
    desc = desc[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].copy()
    desc["l2_norm"] = np.sqrt((df ** 2).sum(axis=0))
    desc["iqr"] = desc["75%"] - desc["25%"]
    desc["skewness"] = df.skew(axis=0)
    desc["description"] = [FEATURE_DESCRIPTIONS.get(col, "") for col in desc.index]
    return desc


def create_splits_and_cv(
    df_unscaled: pd.DataFrame, cfg: TP6Config
) -> dict:
    feature_names = [c for c in df_unscaled.columns if c != "target"]
    X = df_unscaled[feature_names].copy()
    y = df_unscaled["target"].copy()
    y_bins = pd.qcut(y, q=5, labels=False)

    X_dev, X_test, y_dev, y_test, bins_dev, _ = train_test_split(
        X,
        y,
        y_bins,
        test_size=cfg.test_size,
        random_state=cfg.seed,
        stratify=y_bins,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=cfg.val_size_of_dev,
        random_state=cfg.seed,
        stratify=bins_dev,
    )

    kf_train = KFold(
        n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed
    )
    kf_dev = KFold(
        n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed
    )

    return {
        "feature_names": feature_names,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_dev": X_dev,
        "y_dev": y_dev,
        "X_test": X_test,
        "y_test": y_test,
        "kf_train": kf_train,
        "kf_dev": kf_dev,
    }


def export_base_data_artifacts(
    df_scaled: pd.DataFrame,
    df_unscaled: pd.DataFrame,
    stats_scaled: pd.DataFrame,
    stats_unscaled: pd.DataFrame,
    splits: dict,
    data_dir: Path,
) -> None:
    """Save dataset tables, descriptive statistics, and split assignments to data/."""
    data_dir.mkdir(parents=True, exist_ok=True)

    df_scaled.to_csv(data_dir / "diabetes_sklearn_scaled.csv", index_label="patient_id")
    df_unscaled.to_csv(data_dir / "diabetes_clinical_unscaled.csv", index_label="patient_id")
    stats_scaled.to_csv(data_dir / "q1_descriptive_stats_scaled.csv", index_label="variable")
    stats_unscaled.to_csv(data_dir / "q1_descriptive_stats_unscaled.csv", index_label="variable")
    split_records = []
    for split_name, X_part, y_part in [
        ("train", splits["X_train"], splits["y_train"]),
        ("val", splits["X_val"], splits["y_val"]),
        ("test", splits["X_test"], splits["y_test"]),
    ]:
        part_df = X_part.copy()
        part_df["target"] = y_part
        part_df["split"] = split_name
        split_records.append(part_df)

    full_split_df = pd.concat(split_records, axis=0).sort_index()
    full_split_df.to_csv(data_dir / "q3_dataset_with_splits.csv", index_label="patient_id")

    split_summary = (
        full_split_df.groupby("split")["target"]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .loc[["train", "val", "test"]]
    )
    split_summary["fraction"] = split_summary["count"] / len(full_split_df)
    split_summary.to_csv(data_dir / "q3_split_summary.csv")
