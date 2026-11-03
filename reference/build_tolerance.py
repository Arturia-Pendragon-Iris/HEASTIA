import argparse
import json
import os

import numpy as np
import pandas as pd

from heastia.config import REMEASURE_MAP
from heastia.io import load_npz, read_table
from heastia.remeasure import ctr_midventricular, effusion_coverage_fixed, strict_myocardium_hu

STRICT = {s for _, s in REMEASURE_MAP.values()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worklist", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    wl = read_table(args.worklist)
    wl["case_id"] = wl.case_id.astype(str)
    feats = read_table(args.features)
    feats["case_id"] = feats.case_id.astype(str)
    feats = feats.drop_duplicates("case_id").set_index("case_id")
    wl = wl[wl.case_id.isin(feats.index)].sample(n=min(args.n, len(wl)), random_state=args.seed)
    rows = []
    for i, r in enumerate(wl.itertuples(), 1):
        try:
            arr, card, eff = load_npz(r.volume)[0], load_npz(r.cardiac)[0], load_npz(r.effusion)[0]
            rec = dict(case_id=r.case_id)
            for res in (strict_myocardium_hu(arr, card), ctr_midventricular(arr, card), effusion_coverage_fixed(card, eff)):
                rec.update({k: v for k, v in res.items() if k in STRICT})
            rows.append(rec)
        except Exception as e:
            print(f"skip {r.case_id}: {repr(e)[:80]}")
        if i % 100 == 0:
            print(f"{i}/{len(wl)}", flush=True)
    d = pd.DataFrame(rows).set_index("case_id").join(feats, how="left")
    tol = {}
    for f, (_, s) in REMEASURE_MAP.items():
        x = d[[f, s]].apply(pd.to_numeric, errors="coerce").dropna()
        diff = x[s] - x[f]
        b = float(diff.median())
        h = float(np.percentile(np.abs(diff - b), 95))
        tol[f] = dict(remeasure=s, lo=b - h, hi=b + h, n=int(len(x)), median_diff=b)
        print(f"{f:40s} n={len(x):5d} bias={b:+.3f} limits=[{b - h:+.3f}, {b + h:+.3f}]")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(dict(rule="median(d) +/- 95th percentile of |d - median(d)|, d = strict - original", tolerance=tol), fh,
                  indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
