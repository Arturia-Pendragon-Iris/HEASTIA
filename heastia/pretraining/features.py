import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from torch.utils.data import Dataset

from heastia.pretraining.data import AIR_HU, load_volume

LABEL_COLS = ["healthy", "cardiomegaly", "pericardial_effusion", "cad", "hypertension",
              "hcm", "dcm", "myocarditis", "pericarditis"]
SI_AXIS = 2


def assign_folds(patient_ids, n_folds=5):
    folds = np.zeros(len(patient_ids), dtype=np.int64)
    for k, (_, idx) in enumerate(GroupKFold(n_splits=n_folds).split(patient_ids, groups=patient_ids)):
        folds[idx] = k
    return folds


class VolumeSet(Dataset):
    def __init__(self, paths, target_shape=(224, 320, 224)):
        self.paths = list(paths)
        self.target_shape = tuple(target_shape)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        arr = load_volume(self.paths[i])
        if arr is None or tuple(arr.shape) != self.target_shape:
            return {"hu": torch.zeros(self.target_shape, dtype=torch.float32), "idx": i, "ok": False}
        return {"hu": torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)),
                "idx": i, "ok": True}


def augment_view(hu, view, gen, patch, target_shape=(224, 320, 224)):
    if view == 0:
        return hu, 0.0, 0.0
    dev = hu.device
    B = hu.shape[0]
    out = hu
    if torch.rand((), generator=gen, device=dev) < 0.2:
        out = torch.flip(out, dims=[1 + SI_AXIS])
    if torch.rand((), generator=gen, device=dev) < 0.4:
        s = 0.90 + 0.35 * torch.rand((), generator=gen, device=dev).item()
        sz = [max(8, int(round(d * s))) for d in target_shape]
        out = F.interpolate(out.unsqueeze(1), size=sz, mode="trilinear",
                            align_corners=False).squeeze(1)
        fixed = out.new_full((B,) + tuple(target_shape), AIR_HU)
        sl_s, sl_d = [], []
        for o, t in zip(sz, target_shape):
            if o >= t:
                a = (o - t) // 2
                sl_s.append(slice(a, a + t))
                sl_d.append(slice(0, t))
            else:
                a = (t - o) // 2
                sl_s.append(slice(0, o))
                sl_d.append(slice(a, a + o))
        fixed[:, sl_d[0], sl_d[1], sl_d[2]] = out[:, sl_s[0], sl_s[1], sl_s[2]]
        out = fixed
    if torch.rand((), generator=gen, device=dev) < 0.8:
        shift = [int(torch.randint(-1, 2, (), generator=gen, device=dev).item()) * p for p in patch]
        if any(shift):
            moved = out.new_full(out.shape, AIR_HU)
            src, dst = [slice(None)], [slice(None)]
            for ax, s in enumerate(shift):
                n = out.shape[ax + 1]
                if s >= 0:
                    src.append(slice(0, n - s))
                    dst.append(slice(s, n))
                else:
                    src.append(slice(-s, n))
                    dst.append(slice(0, n + s))
            moved[tuple(dst)] = out[tuple(src)]
            out = moved
    if torch.rand((), generator=gen, device=dev) < 0.15:
        sigma = 5.0 + 5.0 * torch.rand((), generator=gen, device=dev).item()
        out = out + torch.randn(out.shape, generator=gen, device=dev) * sigma
    wl = (torch.rand((), generator=gen, device=dev).item() * 2 - 1) * 0.10
    ww = (torch.rand((), generator=gen, device=dev).item() * 2 - 1) * 0.10
    return out, wl, ww


class FeatureCache:
    def __init__(self, root):
        m = json.load(open(f"{root}/meta.json"))
        order = pd.read_parquet(f"{root}/row_order.parquet")["case_id"].tolist()
        self.pos = {c: i for i, c in enumerate(order)}
        self.root, self.ntok, self.dim = root, m["ntok"], m["dim"]
        self.n_views, self.n = m["views"], m["n"]
        self.meta = m
        self._mm = None

    def _open(self):
        if self._mm is None:
            self._mm = [np.memmap(f"{self.root}/view{k}.f16", dtype=np.float16, mode="r",
                                  shape=(self.n, self.ntok, self.dim)) for k in range(self.n_views)]
        return self._mm

    def get(self, cid, view=0):
        return np.asarray(self._open()[view][self.pos[cid]], dtype=np.float32)


class MultiCache:
    def __init__(self, roots):
        self.caches = [FeatureCache(r) for r in roots]
        if len({c.dim for c in self.caches}) != 1 or len({c.ntok for c in self.caches}) != 1:
            raise ValueError("feature caches disagree on token count or width")
        self.dim, self.ntok = self.caches[0].dim, self.caches[0].ntok
        self.n_views = min(c.n_views for c in self.caches)
        self.pos = {}
        for i, c in enumerate(self.caches):
            for cid in c.pos:
                self.pos[cid] = i
        self.n = len(self.pos)

    def get(self, cid, view=0):
        return self.caches[self.pos[cid]].get(cid, view)


def load_bias(npz_paths, case_ids, ntok):
    bias_map, blocks = {}, []
    for p in npz_paths:
        bd = np.load(p, allow_pickle=True)
        base = sum(len(b) for b in blocks)
        for i, c in enumerate(bd["case_id"]):
            bias_map[c] = base + i
        blocks.append(bd["bias"])
    out = np.zeros((len(case_ids), ntok), dtype=np.float32)
    if not blocks:
        return out, 0
    allb = np.concatenate(blocks, axis=0)
    hit = 0
    for i, cid in enumerate(case_ids):
        j = bias_map.get(cid)
        if j is not None:
            out[i] = allb[j].astype(np.float32)
            hit += 1
    return out, hit
