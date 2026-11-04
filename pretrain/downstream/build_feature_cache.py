import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from heastia.pretraining.data import to_three_windows
from heastia.pretraining.features import VolumeSet, augment_view
from heastia.pretraining.models import load_encoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--pool", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--target-shape", type=int, nargs=3, default=[224, 320, 224])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)
    is_main = rank == 0

    target = tuple(args.target_shape)
    enc = load_encoder(args.ckpt, weights="teacher", device=device)
    for p in enc.parameters():
        p.requires_grad = False
    patch = enc.patch_embed.patch_size
    grid = enc.patch_embed.grid_size(target)
    pg = tuple(g // args.pool for g in grid)
    ntok, dim = pg[0] * pg[1] * pg[2], enc.embed_dim

    df = pd.read_parquet(args.manifest)
    if args.limit:
        df = df.iloc[:args.limit]
    N = len(df)
    os.makedirs(args.out_root, exist_ok=True)
    if is_main:
        step = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False).get("step", "?")
        meta = {"n": N, "ntok": ntok, "dim": dim, "grid": list(grid), "patch": list(patch),
                "pooled_grid": list(pg), "pool": args.pool, "views": args.views,
                "ckpt": args.ckpt, "ckpt_step": str(step), "manifest": args.manifest}
        with open(f"{args.out_root}/meta.json", "w") as fh:
            json.dump(meta, fh, indent=2)
        df[["case_id"]].to_parquet(f"{args.out_root}/row_order.parquet", index=False)
        print(f"N={N:,} grid {grid} -> pooled {pg} ({ntok} tokens), {args.views} views, "
              f"{N * ntok * dim * 2 * args.views / 2 ** 30:.1f} GB", flush=True)

    mm, done = [], []
    for k in range(args.views):
        fp, dp = f"{args.out_root}/view{k}.f16", f"{args.out_root}/done{k}.u8"
        mm.append(np.memmap(fp, dtype=np.float16, mode="r+" if os.path.exists(fp) else "w+",
                            shape=(N, ntok, dim)))
        done.append(np.memmap(dp, dtype=np.uint8, mode="r+" if os.path.exists(dp) else "w+",
                              shape=(N,)))

    rows = np.arange(N)[rank::world]
    todo = [int(i) for i in rows if not all(done[k][i] for k in range(args.views))]
    print(f"[rank{rank}] {len(todo):,} of {len(rows):,} rows to encode", flush=True)
    loader = DataLoader(VolumeSet(df["path"].values[todo], target), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=True, shuffle=False)
    gen = torch.Generator(device=device)
    gen.manual_seed(1234 + rank)

    n_bad, n_done, t0 = 0, 0, time.time()
    with torch.no_grad():
        for batch in loader:
            hu = batch["hu"].to(device, non_blocking=True)
            idx = [todo[i] for i in batch["idx"].tolist()]
            okm = batch["ok"].tolist()
            for k in range(args.views):
                aug, wl, ww = augment_view(hu, k, gen, patch, target)
                B = aug.shape[0]
                ct = to_three_windows(aug, wl_jitter=torch.full((B,), wl, device=device),
                                      ww_jitter=torch.full((B,), ww, device=device))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    tok, _ = enc(ct)
                t = tok.float().reshape(B, *grid, dim).permute(0, 4, 1, 2, 3)
                t = F.avg_pool3d(t, args.pool) if args.pool > 1 else t
                arr = t.permute(0, 2, 3, 4, 1).reshape(B, ntok, dim).to(torch.float16).cpu().numpy()
                for b, i in enumerate(idx):
                    if okm[b]:
                        mm[k][i] = arr[b]
            for b, i in enumerate(idx):
                if okm[b]:
                    for k in range(args.views):
                        done[k][i] = 1
                else:
                    n_bad += 1
            n_done += len(idx)
            if is_main and n_done % 200 < args.batch_size:
                r = n_done / (time.time() - t0)
                print(f"[rank0] {n_done:,}/{len(todo):,} {r:.2f} vol/s (x{world}) "
                      f"eta {(len(todo) - n_done) / max(r, 1e-9) / 3600:.2f} h", flush=True)
    for k in range(args.views):
        mm[k].flush()
        done[k].flush()
    print(f"[rank{rank}] finished {n_done:,} volumes, {n_bad} unreadable or off-shape", flush=True)


if __name__ == "__main__":
    main()
