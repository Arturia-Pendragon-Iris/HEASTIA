import json
import os

import blosc
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

AIR_HU = -1000.0

WINDOWS = {
    "lung": (-600.0, 1500.0),
    "mediastinal": (40.0, 400.0),
    "high_attenuation": (400.0, 1800.0),
}
ENCODER_CHANNELS = ["lung", "mediastinal", "high_attenuation"]


def save_blosc(data, metadata, path, cname="zstd", clevel=5):
    comp = blosc.compress(data.tobytes(), typesize=data.itemsize,
                          cname=cname, clevel=clevel, shuffle=blosc.SHUFFLE)
    np.savez(path, data=comp, shape=data.shape, dtype=str(data.dtype),
             metadata=json.dumps(metadata))


def load_blosc(path):
    npz = np.load(path, allow_pickle=True)
    buf = blosc.decompress(npz["data"])
    return np.frombuffer(buf, dtype=np.dtype(npz["dtype"].item())).reshape(npz["shape"])


def load_volume(path):
    try:
        return load_blosc(path)
    except Exception:
        pass
    try:
        data = np.load(path, allow_pickle=True)["data"]
        if isinstance(data, np.ndarray) and data.dtype != object and data.ndim == 3:
            return data
    except Exception:
        pass
    return None


class SSLVolumeDataset(Dataset):
    def __init__(self, manifest_path, target_shape=(224, 320, 224)):
        self.paths = pd.read_parquet(manifest_path)["path"].tolist()
        self.target_shape = tuple(target_shape)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        for k in range(len(self.paths)):
            path = self.paths[(idx + k) % len(self.paths)]
            arr = load_volume(path)
            if arr is not None and tuple(arr.shape) == self.target_shape:
                arr = np.ascontiguousarray(arr).astype(np.float32)
                return {"hu": torch.from_numpy(arr), "path": path}
        raise RuntimeError("no readable volume of the target shape in the manifest")


def case_id(path):
    return os.path.splitext(os.path.basename(path))[0]


def apply_window(hu, wl, ww, out_range=(0.0, 1.0)):
    lo, hi = wl - ww / 2.0, wl + ww / 2.0
    x = torch.clamp((hu - lo) / (hi - lo), 0.0, 1.0)
    a, b = out_range
    return x * (b - a) + a


def to_three_windows(hu, out_range=(0.0, 1.0), wl_jitter=None, ww_jitter=None):
    shape = (-1,) + (1,) * (hu.dim() - 1)
    wl_j = wl_jitter.reshape(shape).to(hu.dtype) if wl_jitter is not None else 0.0
    ww_j = ww_jitter.reshape(shape).to(hu.dtype) if ww_jitter is not None else 0.0
    chans = []
    for name in ENCODER_CHANNELS:
        wl, ww = WINDOWS[name]
        chans.append(apply_window(hu, wl + ww * wl_j, ww * (1.0 + ww_j), out_range=out_range))
    return torch.stack(chans, dim=-4)


def augment_default_config():
    return {
        "enabled": True,
        "flip_si_p": 0.3,
        "scale_p": 0.4,
        "scale_range": [0.90, 1.25],
        "shift_p": 0.8,
        "shift_max_vox": 32,
        "noise_p": 0.15,
        "noise_sigma_hu": [5.0, 10.0],
        "window_jitter": 0.10,
    }


def sample_augment_params(cfg, batch, device, gen):
    def r():
        return torch.rand(batch, device=device, generator=gen)

    scale = torch.ones(batch, device=device)
    m = r() < cfg["scale_p"]
    lo, hi = cfg["scale_range"]
    scale[m] = lo + (hi - lo) * torch.rand(int(m.sum()), device=device, generator=gen)
    shift = torch.zeros(batch, 3, device=device)
    m2 = r() < cfg["shift_p"]
    if m2.any():
        shift[m2] = (torch.rand(int(m2.sum()), 3, device=device, generator=gen) * 2 - 1) \
            * float(cfg["shift_max_vox"])
    nl, nh = cfg["noise_sigma_hu"]
    sigma = torch.where(r() < cfg["noise_p"],
                        nl + (nh - nl) * torch.rand(batch, device=device, generator=gen),
                        torch.zeros(batch, device=device))
    return {"flip_si": r() < cfg["flip_si_p"], "scale": scale, "shift": shift, "sigma": sigma}


def _affine_grid(shape, scale, shift_vox, flip_si, device):
    B = scale.shape[0]
    D, H, W = shape
    theta = torch.zeros(B, 3, 4, device=device)
    inv = 1.0 / scale
    sgn = torch.where(flip_si, -torch.ones_like(inv), torch.ones_like(inv))
    theta[:, 0, 0] = inv * sgn
    theta[:, 1, 1] = inv
    theta[:, 2, 2] = inv
    theta[:, 0, 3] = -2.0 * shift_vox[:, 2] / W
    theta[:, 1, 3] = -2.0 * shift_vox[:, 1] / H
    theta[:, 2, 3] = -2.0 * shift_vox[:, 0] / D
    return F.affine_grid(theta, (B, 1, D, H, W), align_corners=False)


def augment_volume(hu, p, gen):
    B, D, H, W = hu.shape
    grid = _affine_grid((D, H, W), p["scale"], p["shift"], p["flip_si"], hu.device)
    x = F.grid_sample((hu - AIR_HU).unsqueeze(1), grid, mode="bilinear",
                      padding_mode="zeros", align_corners=False)
    out = x.squeeze(1) + AIR_HU
    s = p["sigma"].view(-1, 1, 1, 1)
    if float(s.max()) > 0:
        out = out + torch.randn(out.shape, device=out.device, generator=gen) * s
    return out


def augment_roi_grid(roi, grid_shape, volume_shape, p):
    B = roi.shape[0]
    g0, g1, g2 = grid_shape
    v = roi.reshape(B, 1, g0, g1, g2)
    shift_cells = p["shift"].clone()
    for i in range(3):
        shift_cells[:, i] *= grid_shape[i] / float(volume_shape[i])
    grid = _affine_grid((g0, g1, g2), p["scale"], shift_cells, p["flip_si"], roi.device)
    out = F.grid_sample(v, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return out.reshape(B, -1)


class HeartSegmenter:
    SEG_ADD = 96.0
    SEG_DIV = 813.0

    def __init__(self, model_path, device="cuda", microbatch=2):
        self.model = torch.jit.load(model_path, map_location=device).to(device).eval()
        self.microbatch = microbatch

    @torch.no_grad()
    def roi(self, hu):
        x = 2.0 * torch.clamp((hu + self.SEG_ADD) / self.SEG_DIV, 0.0, 1.0) - 1.0
        x = x.permute(0, 1, 4, 2, 3).contiguous()
        outs = []
        for i in range(0, x.shape[0], self.microbatch):
            with torch.autocast("cuda", dtype=torch.float16):
                seg = F.softmax(self.model(x[i:i + self.microbatch]), dim=1)
            outs.append((1.0 - seg[:, 0:1]).float())
        return torch.cat(outs, dim=0).permute(0, 1, 3, 4, 2).contiguous()

    @torch.no_grad()
    def roi_on_grid(self, hu, grid):
        return F.adaptive_avg_pool3d(self.roi(hu), grid).flatten(1)


class CachedHeartROI:
    def __init__(self, segmenter, grid, cache_root, enabled=True, version="heart_roi"):
        self.seg = segmenter
        self.grid = tuple(grid)
        self.N = self.grid[0] * self.grid[1] * self.grid[2]
        self.dir = os.path.join(cache_root, f"{version}_{'x'.join(str(g) for g in self.grid)}")
        self.enabled = enabled
        if enabled:
            os.makedirs(self.dir, exist_ok=True)

    def _path(self, cid):
        return os.path.join(self.dir, f"{cid}.npy")

    def _load(self, cid):
        p = self._path(cid)
        if os.path.exists(p):
            try:
                return np.load(p)
            except Exception:
                return None
        return None

    def _store(self, cid, vec):
        tmp = self._path(cid) + f".tmp{os.getpid()}.npy"
        np.save(tmp, vec.astype(np.float16))
        os.replace(tmp, self._path(cid))

    @torch.no_grad()
    def __call__(self, hu, case_ids):
        out = [None] * hu.shape[0]
        miss = []
        for i, cid in enumerate(case_ids):
            v = self._load(cid) if self.enabled else None
            if v is not None and v.shape[0] == self.N:
                out[i] = torch.from_numpy(v.astype(np.float32))
            else:
                miss.append(i)
        if miss:
            computed = self.seg.roi_on_grid(hu[miss], self.grid).float().cpu()
            for j, i in enumerate(miss):
                vec = computed[j].numpy()
                out[i] = torch.from_numpy(vec)
                if self.enabled:
                    self._store(case_ids[i], vec)
        return torch.stack(out).to(hu.device)
