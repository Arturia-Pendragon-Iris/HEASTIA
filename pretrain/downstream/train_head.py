import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

from heastia.pretraining.features import LABEL_COLS, MultiCache, assign_folds, load_bias
from heastia.pretraining.heads import CrossAttnHead
from heastia.pretraining.metrics import report, score


class FeatureSet(Dataset):
    def __init__(self, cache, cids, y, weight, bias, n_views, train):
        self.cache, self.cids, self.y, self.weight, self.bias = cache, list(cids), y, weight, bias
        self.n_views, self.train = n_views, train

    def __len__(self):
        return len(self.cids)

    def __getitem__(self, i):
        v = np.random.randint(0, self.n_views) if self.train else 0
        return (torch.from_numpy(self.cache.get(self.cids[i], v)), torch.from_numpy(self.y[i]),
                torch.from_numpy(self.weight[i]), torch.from_numpy(self.bias[i]))


def masked_bce(logits, y, pos_weight, sample_weight):
    mask = (y != -1).float() * sample_weight
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, y.clamp(0, 1), reduction="none", pos_weight=pos_weight)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def predict(model, loader, device, use_bias):
    model.eval()
    P, Y = [], []
    for x, y, _, b in loader:
        bias = b.to(device, non_blocking=True) if use_bias else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x.to(device, non_blocking=True), attn_bias=bias)
        P.append(torch.sigmoid(out.float()).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def load_labels(paths, exclude_sets):
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    if exclude_sets:
        df = df[~df.set.isin(exclude_sets)].reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--test-fold", type=int, required=True)
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda"
    cols = LABEL_COLS
    n_folds = cfg["n_folds"]
    use_bias, use_dw = cfg["use_heart_bias"], cfg["use_cohort_downweight"]

    cache = MultiCache(cfg["feature_caches"])
    df = load_labels(cfg["labels"], cfg.get("exclude_sets"))
    df = df[[c in cache.pos for c in df.case_id]].reset_index(drop=True)
    df["fold"] = assign_folds(df.patient_id.astype(str).values, n_folds)
    Y = df[cols].values.astype(np.float32)

    W = np.ones_like(Y)
    if use_dw:
        for label, cohorts in cfg["deterministic_cohorts"].items():
            m = df.set.isin(cohorts).values
            W[m, cols.index(label)] = cfg["downweight_factor"]
            print(f"cohort downweight: {m.sum():,} rows x{cfg['downweight_factor']} on {label}")

    bias = np.zeros((len(df), cache.ntok), dtype=np.float32)
    if use_bias:
        bias, hit = load_bias(cfg["heart_bias"], df.case_id.values, cache.ntok)
        print(f"heart bias: {hit:,}/{len(df):,} cases matched")

    val_fold = (args.test_fold + 1) % n_folds
    te = (df.fold == args.test_fold).values
    va = (df.fold == val_fold).values
    tr = ~(te | va)
    for a, b, name in [(tr, te, "train/test"), (tr, va, "train/val"), (va, te, "val/test")]:
        if set(df.patient_id[a]) & set(df.patient_id[b]):
            raise RuntimeError(f"{name} patient overlap")
    print(f"test fold {args.test_fold}, val fold {val_fold}: "
          f"train {tr.sum():,} | val {va.sum():,} | test {te.sum():,}")

    def loader(m, train):
        return DataLoader(FeatureSet(cache, df.case_id.values[m], Y[m], W[m], bias[m],
                                     cache.n_views, train),
                          batch_size=cfg["batch_size"], shuffle=train, num_workers=cfg["workers"],
                          pin_memory=True, drop_last=train, persistent_workers=cfg["workers"] > 0)

    dl_tr, dl_va, dl_te = loader(tr, True), loader(va, False), loader(te, False)
    pw = torch.tensor([min((Y[tr, c] == 0).sum() / max((Y[tr, c] == 1).sum(), 1), 10.0)
                       for c in range(len(cols))], dtype=torch.float32, device=device)

    model = CrossAttnHead(in_dim=cache.dim, n_tok=cache.ntok, n_class=len(cols),
                          p_drop=cfg["dropout"]).to(device)
    print(f"head {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, "
          f"heart_bias={use_bias} cohort_downweight={use_dw}, {cache.n_views} views")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"],
                                                total_steps=cfg["epochs"] * len(dl_tr),
                                                pct_start=0.15)

    tag = f"fold{args.test_fold}_nf{n_folds}"
    best, best_dt = -1.0, None
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        tot, nb, t0 = 0.0, 0, time.time()
        for x, y, w, b in dl_tr:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)
            bb = b.to(device, non_blocking=True) if use_bias else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = masked_bce(model(x, attn_bias=bb).float(), y, pw, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        Pv, Yv = predict(model, dl_va, device, use_bias)
        Pt, Yt = predict(model, dl_te, device, use_bias)
        dv, dt = score(Pv, Yv, cols), score(Pt, Yt, cols)
        print(f"epoch {ep:>2}/{cfg['epochs']} loss {tot / max(nb, 1):.4f} {time.time() - t0:.0f}s "
              f"val {dv.auc.mean():.4f} test {dt.auc.mean():.4f}", flush=True)
        if dv.auc.mean() > best:
            best, best_dt = dv.auc.mean(), dt
            dt.to_csv(f"{cfg['out_dir']}/{tag}_test_best.csv", index=False)
            np.savez_compressed(f"{cfg['out_dir']}/{tag}_test_preds.npz", P=Pt, Y=Yt,
                                labels=np.array(cols), epoch=ep, case_id=df.case_id.values[te],
                                set=df.set.values[te])
            torch.save({"model": model.state_dict(), "epoch": ep, "cols": cols, "config": cfg,
                        "ntok": cache.ntok, "dim": cache.dim},
                       f"{cfg['out_dir']}/{tag}_best.pt")

    print(f"\nbest val macro AUC {best:.4f}; test at that epoch:\n{report(best_dt)}")
    with open(f"{cfg['out_dir']}/{tag}_summary.json", "w") as fh:
        json.dump({"test_fold": args.test_fold, "n_folds": n_folds, "best_val_auc": best,
                   "n_train": int(tr.sum()), "config": cfg}, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
