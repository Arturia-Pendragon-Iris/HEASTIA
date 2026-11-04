import glob

import numpy as np
import torch
import torch.nn.functional as F
from heastia.pretraining.data import to_three_windows
from heastia.pretraining.heads import CrossAttnHead
from heastia.pretraining.models import load_encoder

from .config import HEALTHY_CUT, P_FLOOR

TARGET_SHAPE = (224, 320, 224)


class FMEngine:
    def __init__(self, encoder_ckpt, head_patterns, pool=2, device="cuda"):
        self.device = device
        self.enc = load_encoder(encoder_ckpt, weights="teacher", device=device)
        for p in self.enc.parameters():
            p.requires_grad = False
        self.dim = self.enc.embed_dim
        self.grid = tuple(self.enc.patch_embed.grid_size(TARGET_SHAPE))
        self.pool = pool
        self.pgrid = tuple(g // pool for g in self.grid)
        self.ntok = int(np.prod(self.pgrid))
        self.heads, self.use_bias, self.cols = [], [], None
        paths = sorted(p for pat in head_patterns for p in glob.glob(pat))
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            self.cols = list(ck["cols"])
            h = CrossAttnHead(in_dim=self.dim, n_tok=ck["model"]["pos"].shape[1], n_class=len(self.cols))
            h.load_state_dict(ck["model"])
            self.heads.append(h.eval().to(device))
            self.use_bias.append(bool((ck.get("config") or {}).get("use_heart_bias", False)))
        if not self.heads:
            raise FileNotFoundError(f"no head checkpoints match {head_patterns}")
        self.info = dict(n_heads=len(self.heads), grid=list(self.grid), pooled_grid=list(self.pgrid))

    @torch.no_grad()
    def encode(self, hu):
        if tuple(hu.shape) != TARGET_SHAPE:
            raise ValueError(f"volume shape {tuple(hu.shape)} != {TARGET_SHAPE}")
        x = torch.from_numpy(np.ascontiguousarray(hu, dtype=np.float32))[None].to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok, g = self.enc(to_three_windows(x))
        t = tok.float().reshape(1, *g, self.dim).permute(0, 4, 1, 2, 3)
        t = F.avg_pool3d(t, self.pool) if self.pool > 1 else t
        return t.permute(0, 2, 3, 4, 1).reshape(1, -1, self.dim)

    @torch.no_grad()
    def head_with_attention(self, h, tok, bias=None):
        x = h.proj(tok) + h.pos
        r = h.readout
        kv = r.norm_kv(x)
        q = r.norm_q(r.q).unsqueeze(0)
        mask = None
        if bias is not None:
            n_class, heads, n_tok = r.q.shape[0], r.attn.num_heads, bias.shape[-1]
            mask = bias.reshape(1, 1, 1, n_tok).expand(1, heads, n_class, n_tok).reshape(heads, n_class, n_tok)
        out, w = r.attn(q, kv, kv, need_weights=True, average_attn_weights=True, attn_mask=mask)
        out = out + r.mlp(r.norm2(out))
        logit = (out * r.out_w.unsqueeze(0)).sum(-1) + r.out_b
        return logit[0], w[0]

    @torch.no_grad()
    def predict(self, hu, bias=None, fold=None):
        tok = self.encode(hu)
        b = torch.from_numpy(np.asarray(bias, dtype=np.float32)).to(self.device) if bias is not None else None
        idx = range(len(self.heads)) if fold is None else [int(fold)]
        probs, attns = [], []
        for i in idx:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit, w = self.head_with_attention(self.heads[i], tok, b if self.use_bias[i] else None)
            probs.append(torch.sigmoid(logit.float()).cpu().numpy())
            attns.append(w.float().cpu().numpy())
        probs = np.stack(probs)
        a = np.stack(attns).mean(0)
        return dict(p={c: float(v) for c, v in zip(self.cols, probs.mean(0))},
                    fold_std={c: float(v) for c, v in zip(self.cols, probs.std(0))},
                    attention={c: a[i].reshape(self.pgrid) for i, c in enumerate(self.cols)})


def fm_status(p, healthy_ref, cut=HEALTHY_CUT):
    st = {}
    for lab, v in p.items():
        q = np.asarray(healthy_ref[lab]["all_p"])
        grid = np.linspace(0, 1, len(q))
        rank = float(np.interp(v, q, grid))
        if lab == "healthy":
            thr = float(np.interp(1 - cut, grid, q))
            rank = 1.0 - rank
            st[lab] = dict(p=v, thr=thr, pos=bool(v >= thr), p_rank=rank, bnd_rank=cut, u1=float(-abs(rank - cut)))
            continue
        st[lab] = dict(p=v, thr=float(np.interp(cut, grid, q)), pos=bool(rank >= cut and v >= P_FLOOR), p_rank=rank,
                       bnd_rank=cut, u1=float(-abs(rank - cut)))
    return st


def risk_tier(tiers, label, p):
    t = (tiers or {}).get(label)
    if t is None or p is None:
        return None
    return "low" if p < t["low"] else ("high" if p > t["high"] else "medium")
