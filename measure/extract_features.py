import argparse
import os
import time
from multiprocessing import Pool

import pandas as pd

from heastia.features import case_features
from heastia.io import load_npz, read_table


def run_job(job):
    cid, vol, card, eff = job
    try:
        rec = case_features(load_npz(vol)[0], load_npz(card)[0], load_npz(eff)[0])
        rec.update(case_id=cid, error="")
    except Exception as e:
        rec = dict(case_id=cid, error=repr(e)[:200])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worklist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    wl = read_table(args.worklist)
    wl["case_id"] = wl.case_id.astype(str)
    wl = wl[wl.volume.map(os.path.isfile) & wl.cardiac.map(os.path.isfile) & wl.effusion.map(os.path.isfile)]
    if args.limit:
        wl = wl.head(args.limit)
    ckpt = os.path.splitext(args.out)[0] + ".ckpt.csv"
    done = set(pd.read_csv(ckpt, usecols=["case_id"], dtype=str).case_id) if os.path.exists(ckpt) else set()
    jobs = [(r.case_id, r.volume, r.cardiac, r.effusion) for r in wl.itertuples() if r.case_id not in done]
    print(f"{len(jobs):,} cases to extract, {len(done):,} already done", flush=True)

    rows, t0 = [], time.time()

    def flush():
        if rows:
            pd.DataFrame(rows).to_csv(ckpt, mode="a", header=not os.path.exists(ckpt), index=False)
            rows.clear()

    with Pool(args.workers) as pool:
        for i, rec in enumerate(pool.imap(run_job, jobs, chunksize=4), 1):
            rows.append(rec)
            if len(rows) >= 200:
                flush()
            if i % 100 == 0:
                rate = (time.time() - t0) / i
                print(f"[{i}/{len(jobs)}] {rate:.2f} s/case, eta {rate * (len(jobs) - i) / 3600:.1f} h", flush=True)
    flush()
    if os.path.exists(ckpt):
        full = pd.read_csv(ckpt, dtype={"case_id": str})
        full.to_parquet(args.out, index=False)
        print(f"wrote {args.out}: {len(full):,} rows, {full.error.fillna('').ne('').sum()} errors")


if __name__ == "__main__":
    main()
