import argparse
import os
import time

import torch
import yaml
from torch.utils.data import DataLoader, DistributedSampler

from heastia.pretraining.data import CachedHeartROI, HeartSegmenter, SSLVolumeDataset, case_id
from heastia.pretraining.models import PatchEmbed3D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)

    shape = tuple(cfg["data"]["target_shape"])
    grid = PatchEmbed3D(patch_size=tuple(cfg["model"]["patch_size"])).grid_size(shape)
    hc = cfg["heart_roi"]
    heart = CachedHeartROI(HeartSegmenter(hc["model_path"], device=device), grid,
                           cache_root=hc["cache_root"], enabled=True)

    ds = SSLVolumeDataset(args.manifest or cfg["data"]["manifest"], shape)
    todo = [i for i, p in enumerate(ds.paths) if not os.path.exists(heart._path(case_id(p)))]
    ds.paths = [ds.paths[i] for i in todo]
    if rank == 0:
        print(f"{len(todo):,} cases without a cached ROI on grid {grid}", flush=True)
    if not ds.paths:
        return
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=False) if world > 1 else None
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=False,
                        num_workers=cfg["data"]["num_workers"], pin_memory=True)
    n, t0 = 0, time.time()
    for batch in loader:
        hu = batch["hu"].to(device, non_blocking=True)
        heart(hu.unsqueeze(1), [case_id(p) for p in batch["path"]])
        n += hu.shape[0]
        if rank == 0 and n % 200 < args.batch_size:
            print(f"[rank0] {n:,} cases, {n / (time.time() - t0):.1f}/s (x{world})", flush=True)
    if rank == 0:
        print(f"done, rank0 processed {n:,}", flush=True)


if __name__ == "__main__":
    main()
