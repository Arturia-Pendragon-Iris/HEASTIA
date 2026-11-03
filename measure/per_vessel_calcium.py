import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from heastia.calcium import CalciumScorer
from heastia.coronary import VESSELS, per_vessel_agatston, segment_landmarks, vessel_labels
from heastia.io import load_npz, read_table
from measure.score_calcium import spacing_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worklist", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-thickness", type=float, default=1.5)
    args = ap.parse_args()

    wl = read_table(args.worklist)
    wl["case_id"] = wl.case_id.astype(str)
    prev = pd.read_csv(args.out, dtype={"case_id": str}) if os.path.exists(args.out) else pd.DataFrame(columns=["case_id"])
    rows, done = prev.to_dict("records"), set(prev.case_id)
    scorer = CalciumScorer(args.model)
    keys = VESSELS + ["aortic_wall", "non_coronary"]
    for i, r in enumerate(wl.itertuples(), 1):
        if r.case_id in done:
            continue
        t0 = time.time()
        try:
            arr, meta = load_npz(r.original)
            sp = spacing_of(meta)
            if sp[2] > args.max_thickness:
                raise ValueError(f"slice thickness {sp[2]} mm > {args.max_thickness} mm")
            res = scorer(arr, sp)
            cor, heart, aorta = segment_landmarks(arr, sp, args.cache, r.case_id)
            vlab, lm = vessel_labels(cor, heart, aorta, sp)
            pv, lesions = per_vessel_agatston(res["volume"], res["mask"], res["spacing"], res["stride"], cor, vlab, sp,
                                              heart=heart, aorta=aorta, landmarks=lm)
            total = res["agatston"]
            row = dict(case_id=r.case_id, agatston_total=total, n_lesions=res["n_lesions"], stride=res["stride"],
                       coronary_tree_ml=float(cor.sum() * np.prod(sp) / 1000),
                       **{f"{v}_agatston": pv[v]["agatston"] for v in keys}, **{f"{v}_n": pv[v]["n_lesions"] for v in keys},
                       region_assigned_agatston=sum(l["agatston"] for l in lesions if l["how"] == "region"),
                       assigned_frac=(sum(pv[v]["agatston"] for v in VESSELS) / total if total else None),
                       n_vessels_positive=sum(pv[v]["agatston"] > 0 for v in VESSELS), lesions=json.dumps(lesions), error="")
        except Exception as e:
            row = dict(case_id=r.case_id, error=repr(e)[:200])
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"[{i}/{len(wl)}] {r.case_id} total={row.get('agatston_total')} {row['seconds']}s {row['error']}", flush=True)


if __name__ == "__main__":
    main()
