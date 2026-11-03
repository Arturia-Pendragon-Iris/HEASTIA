import numpy as np
import pandas as pd

from heastia.io import read_table

QGRID = np.linspace(0, 1, 401)


def load_cohort(labels_path, features_path):
    lab = read_table(labels_path)
    lab["case_id"] = lab.case_id.astype(str)
    feat = read_table(features_path)
    feat["case_id"] = feat.case_id.astype(str)
    feat = feat.drop(columns=[c for c in ("error",) if c in feat.columns]).drop_duplicates("case_id")
    df = lab.merge(feat, on="case_id", how="inner")
    if "patient_id" not in df.columns:
        df["patient_id"] = df.case_id
    df["patient_id"] = df.patient_id.fillna(df.case_id).astype(str)
    return df


def target(df, label):
    if label == "abnormal":
        y = df["healthy"].to_numpy()
        return np.where(y < 0, -1, 1 - y)
    return df[label].to_numpy()


def numeric(df, cols):
    return df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
