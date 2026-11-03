import argparse
import json
import os

import numpy as np

from heastia.config import LABELS, RISK_HIGH_SPEC, RISK_LOW_SENS
from heastia.io import read_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pred = read_table(args.predictions)
    lab = read_table(args.labels)
    pred["case_id"], lab["case_id"] = pred.case_id.astype(str), lab.case_id.astype(str)
    df = pred.merge(lab[["case_id"] + LABELS], on="case_id", how="inner")
    out = {}
    for c in LABELS:
        m = df[c].isin([0, 1]) & np.isfinite(df[f"p_{c}"])
        y, p = df.loc[m, c].astype(int).to_numpy(), df.loc[m, f"p_{c}"].to_numpy(float)
        out[c] = dict(low=float(np.percentile(p[y == 1], 100 - RISK_LOW_SENS)),
                      high=float(np.percentile(p[y == 0], RISK_HIGH_SPEC[c])), n=int(len(y)))
        print(f"{c:22s} n={len(y):6d} low<{out[c]['low']:.4f} high>{out[c]['high']:.4f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
