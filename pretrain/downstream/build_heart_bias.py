import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from heastia.pretraining.data import CachedHeartROI, HeartSegmenter
from heastia.pretraining.features import VolumeSet
from heastia.pretraining.models import PatchEmbed3D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=int, default=2)
    ap.add_argument("--strength", type=float, default=3.0)
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--dilate-iters", type=int, default=1)
    ap.add_argument("--no-compute-missing", action="store_true")
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    shape = tuple(cfg["data"]["target_shape"])
    grid = PatchEmbed3D(patch_size=tuple(cfg["model"]["patch_size"])).grid_size(shape)
    pooled = tuple(g // args.pool for g in grid)
    df = pd.read_parquet(args.labels)[["case_id", "path"]].reset_index(drop=True)

    hc = cfg["heart_roi"]
    cache = CachedHeartROI(None, grid, cache_root=hc["cache_root"], enabled=True)
    missing = [i for i, c in enumerate(df.case_id) if not os.path.exists(cache._path(c))]
    print(f"{len(df) - len(missing):,}/{len(df):,} cases already have a cached heart ROI")
    if missing and not args.no_compute_missing:
        cache.seg = HeartSegmenter(hc["model_path"], device="cuda")
        loader = DataLoader(VolumeSet(df.path.values[missing], shape), batch_size=2, num_workers=4)
        for batch in loader:
            ok = batch["ok"].numpy()
            if ok.any():
                ids = [df.case_id.values[missing[i]] for i in batch["idx"].numpy()[ok]]
                cache(batch["hu"][ok].cuda().unsqueeze(1), ids)

    bias = np.zeros((len(df), pooled[0] * pooled[1] * pooled[2]), dtype=np.float16)
    n_hit = 0
    for i, cid in enumerate(df.case_id):
        v = cache._load(cid)
        if v is None:
            continue
        p = torch.from_numpy(v.astype(np.float32).reshape(1, 1, *grid))
        p = F.avg_pool3d(p, args.pool)
        for _ in range(args.dilate_iters):
            p = F.max_pool3d(p, kernel_size=3, stride=1, padding=1)
        bias[i] = (args.strength * torch.log(p.clamp(args.floor, 1.0))).reshape(-1).numpy()
        n_hit += 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, case_id=df.case_id.values, bias=bias,
             meta=dict(strength=args.strength, floor=args.floor, dilate_iters=args.dilate_iters))
    print(f"wrote {args.out}: {n_hit:,}/{len(df):,} cases with a heart bias, "
          f"{len(df) - n_hit:,} left unconstrained")


if __name__ == "__main__":
    main()
