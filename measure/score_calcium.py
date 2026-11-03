import argparse
import os
import time

import pandas as pd

from heastia.calcium import CalciumScorer
from heastia.io import load_npz, read_table


def spacing_of(meta):
    for key in ("Resolution", "spacing"):
        if meta.get(key):
            return tuple(float(v) for v in meta[key])
    raise ValueError("voxel spacing missing from the volume metadata")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worklist", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    wl = read_table(args.worklist)
    wl["case_id"] = wl.case_id.astype(str)
    done = set(pd.read_csv(args.out, dtype={"case_id": str}).case_id) if os.path.exists(args.out) else set()
    scorer = CalciumScorer(args.model, batch_size=args.batch_size)
    for i, r in enumerate(wl.itertuples(), 1):
        if r.case_id in done:
            continue
        t0 = time.time()
        try:
            vol, meta = load_npz(r.original)
            sp = spacing_of(meta)
            res = scorer(vol, sp)
            row = dict(case_id=r.case_id, agatston=res["agatston"], n_lesions=res["n_lesions"], slice_thickness_mm=sp[2],
                       z_stride=res["stride"], effective_thickness_mm=res["effective_thickness_mm"], error="")
        except Exception as e:
            row = dict(case_id=r.case_id, error=repr(e)[:200])
        row["seconds"] = round(time.time() - t0, 1)
        pd.DataFrame([row]).to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
        print(f"[{i}/{len(wl)}] {r.case_id} agatston={row.get('agatston')} {row['seconds']}s {row['error']}", flush=True)


if __name__ == "__main__":
    main()
