import argparse
import glob

import numpy as np
import pandas as pd
import torch

from heastia.pretraining.features import MultiCache, load_bias
from heastia.pretraining.heads import CrossAttnHead
from heastia.pretraining.metrics import report, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", required=True, nargs="+")
    ap.add_argument("--feature-caches", required=True, nargs="+")
    ap.add_argument("--heart-bias", nargs="*", default=[])
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    device = "cuda"

    paths = sorted(p for pat in args.heads for p in glob.glob(pat))
    cache = MultiCache(args.feature_caches)
    if args.labels:
        df = pd.read_parquet(args.labels)
        df = df[df.case_id.isin(cache.pos)].reset_index(drop=True)
    else:
        df = pd.DataFrame({"case_id": sorted(cache.pos)})
    cids = df.case_id.values

    probs, cols = [], None
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cols = ck["cols"]
        use_bias = ck["config"]["use_heart_bias"]
        model = CrossAttnHead(in_dim=cache.dim, n_tok=cache.ntok, n_class=len(cols)).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        bias = None
        if use_bias:
            bias, hit = load_bias(args.heart_bias, cids, cache.ntok)
            if hit < len(cids):
                print(f"{len(cids) - hit:,} cases have no heart bias and are read unconstrained")
        P = np.zeros((len(cids), len(cols)), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(cids), args.batch_size):
                x = torch.from_numpy(np.stack([cache.get(c, 0) for c in cids[s:s + args.batch_size]]))
                b = torch.from_numpy(bias[s:s + args.batch_size]).to(device) if use_bias else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(x.to(device), attn_bias=b)
                P[s:s + args.batch_size] = torch.sigmoid(o.float()).cpu().numpy()
        probs.append(P)
        print(f"{p}: done")

    P = np.mean(probs, axis=0)
    out = df[["case_id"]].copy()
    for j, c in enumerate(cols):
        out[f"p_{c}"] = P[:, j]
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out):,} cases, ensemble of {len(paths)} heads")
    if args.labels and set(cols) <= set(df.columns):
        Y = df[cols].values.astype(np.float32)
        print(report(score(P, Y, cols)))


if __name__ == "__main__":
    main()
