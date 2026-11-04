import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from heastia.pretraining.data import load_volume


def foreground_bbox_ratio(arr, hu_threshold=-1000):
    fg = arr > hu_threshold
    extents = []
    for axis in range(arr.ndim):
        proj = fg.any(axis=tuple(a for a in range(arr.ndim) if a != axis))
        idx = np.nonzero(proj)[0]
        if idx.size == 0:
            return 0.0, (0,) * arr.ndim
        extents.append((int(idx[0]), int(idx[-1])))
    bbox = tuple(hi - lo + 1 for lo, hi in extents)
    return int(np.prod(bbox)) / int(np.prod(arr.shape)), bbox


def scan_one(item):
    dataset, path = item
    arr = load_volume(path)
    if arr is None:
        return dict(dataset=dataset, path=path, status="unreadable", ratio=None,
                    shape=None, bbox_shape=None)
    ratio, bbox = foreground_bbox_ratio(arr)
    return dict(dataset=dataset, path=path, status="ok", ratio=ratio,
                shape=str(tuple(arr.shape)), bbox_shape=str(bbox))


def list_cases(root):
    cases = []
    for d in sorted(os.listdir(root)):
        dpath = os.path.join(root, d)
        if os.path.isdir(dpath):
            cases += [(d, f) for f in sorted(glob.glob(os.path.join(dpath, "*.npz")))]
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qc-csv", default=None)
    ap.add_argument("--exempt", default="pretrain/configs/cardiac_exempt_datasets.json")
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--target-shape", type=int, nargs=3, default=[224, 320, 224])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    qc_csv = args.qc_csv or os.path.splitext(args.out)[0] + "_qc.csv"
    if os.path.exists(qc_csv):
        qc = pd.read_csv(qc_csv)
        print(f"reusing QC scan {qc_csv} ({len(qc):,} cases)")
    else:
        cases = list_cases(args.root)
        if args.limit:
            cases = cases[:args.limit]
        print(f"scanning {len(cases):,} cases with {args.workers} workers", flush=True)
        rows = []
        with Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(scan_one, cases, chunksize=8), 1):
                rows.append(r)
                if i % 2000 == 0:
                    print(f"  {i:,}/{len(cases):,}", flush=True)
        qc = pd.DataFrame(rows).sort_values(["dataset", "path"]).reset_index(drop=True)
        os.makedirs(os.path.dirname(os.path.abspath(qc_csv)), exist_ok=True)
        qc.to_csv(qc_csv, index=False)

    with open(args.exempt) as fh:
        exempt = set(json.load(fh)["cardiac_exempt_datasets"])
    target = str(tuple(args.target_shape))
    ok = qc.status == "ok"
    low = qc.ratio.fillna(0) < args.threshold
    qc["exclude_reason"] = ""
    qc.loc[~ok, "exclude_reason"] = "unreadable"
    qc.loc[ok & low & ~qc.dataset.isin(exempt), "exclude_reason"] = f"bbox_ratio<{args.threshold}"
    qc.loc[ok & (qc.exclude_reason == "") & (qc["shape"] != target), "exclude_reason"] = "off_shape"

    kept = qc[qc.exclude_reason == ""].copy()
    kept["case_id"] = kept.path.map(lambda p: os.path.splitext(os.path.basename(p))[0])
    kept["cardiac_exempt"] = kept.dataset.isin(exempt)
    kept = kept.rename(columns={"ratio": "qc_bbox_ratio"})
    kept = kept[["dataset", "case_id", "path", "cardiac_exempt", "qc_bbox_ratio", "shape",
                 "bbox_shape"]].sort_values(["dataset", "case_id"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    kept.to_parquet(args.out, index=False)

    print(f"\n{len(qc):,} scanned, {len(kept):,} kept -> {args.out}")
    print(qc.exclude_reason.replace("", "kept").value_counts().to_string())
    summary = qc.assign(kept=qc.exclude_reason == "").groupby("dataset").agg(
        total=("path", "size"), kept=("kept", "sum"))
    print("\n" + summary.to_string())


if __name__ == "__main__":
    main()
