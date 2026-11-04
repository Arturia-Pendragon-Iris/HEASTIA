import argparse
import os

import numpy as np
import pandas as pd

from heastia.pretraining.features import LABEL_COLS


def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = read_table(args.table)
    required = ["path", "patient_id"] + LABEL_COLS
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"missing columns: {missing_cols}")
    if "set" not in df.columns:
        df["set"] = ""

    exists = df["path"].map(os.path.exists)
    if (~exists).any():
        print(f"dropping {(~exists).sum()} rows whose volume is missing")
    df = df[exists].reset_index(drop=True)

    bad = ~df[LABEL_COLS].isin([-1, 0, 1]).all(axis=1)
    if bad.any():
        raise SystemExit(f"{bad.sum()} rows have label values outside {{-1, 0, 1}}")
    df[LABEL_COLS] = df[LABEL_COLS].astype(np.int8)
    df["patient_id"] = df["patient_id"].astype(str)
    df["case_id"] = df["path"].map(lambda p: os.path.splitext(os.path.basename(p))[0])
    if df.case_id.duplicated().any():
        raise SystemExit("case_id (file stem) must be unique")

    out = df[["case_id", "patient_id", "set", "path"] + LABEL_COLS]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"wrote {args.out}")
    print(f"{'label':22} {'pos':>8} {'neg':>8} {'masked':>8}")
    for c in LABEL_COLS:
        s = out[c]
        print(f"{c:22} {(s == 1).sum():>8,} {(s == 0).sum():>8,} {(s == -1).sum():>8,}")


if __name__ == "__main__":
    main()
