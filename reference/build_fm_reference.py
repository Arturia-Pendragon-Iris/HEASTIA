import argparse
import os
import pickle

import numpy as np
import yaml

from heastia.fm import FMEngine
from heastia.io import load_npz, read_table
from reference.common import QGRID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    df = read_table(args.labels)
    df = df[(df["healthy"] == 1) & df.volume.map(lambda p: isinstance(p, str) and os.path.exists(p))]
    if "patient_id" in df.columns:
        df = df.drop_duplicates("patient_id")
    df = df.sample(n=min(args.n, len(df)), random_state=args.seed)
    fm = FMEngine(cfg["encoder_ckpt"], cfg["heads"], pool=cfg.get("pool", 2))
    P, ids = [], []
    for i, r in enumerate(df.itertuples(), 1):
        try:
            P.append([fm.predict(load_npz(r.volume)[0])["p"][c] for c in fm.cols])
            ids.append(str(r.case_id))
        except Exception as e:
            print(f"skip {r.case_id}: {repr(e)[:80]}")
        if i % 100 == 0:
            print(f"{i}/{len(df)}", flush=True)
    P = np.asarray(P)
    ref = {c: dict(all_p=np.quantile(P[:, j], QGRID), p95=float(np.percentile(P[:, j], 95)), n=len(P))
           for j, c in enumerate(fm.cols)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump(dict(cases=ids, labels=fm.cols, qgrid=QGRID, ref=ref), fh)
    print(f"wrote {args.out}: {len(ids)} healthy cases")


if __name__ == "__main__":
    main()
