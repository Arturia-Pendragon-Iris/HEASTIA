import numpy as np
import torch
from scipy import ndimage

SLICE_SIZE = 512
TRAINED_THICKNESS_MM = (2.5, 5.0)
TARGET_THICKNESS_MM = 3.0
MAX_STRIDE = 16


def z_stride(thickness, lo=TRAINED_THICKNESS_MM[0], hi=TRAINED_THICKNESS_MM[1], target=TARGET_THICKNESS_MM,
             max_stride=MAX_STRIDE):
    if not thickness or thickness <= 0:
        return 1
    usable = [k for k in range(1, max_stride + 1) if lo <= k * thickness <= hi]
    return min(usable, key=lambda k: abs(k * thickness - target)) if usable else 1


def lesion_scores(vol_hu, mask, spacing, min_object_voxels=1):
    coords = np.nonzero(mask)
    if len(coords[0]) == 0:
        return None
    box = tuple(slice(int(c.min()), int(c.max()) + 1) for c in coords)
    labeled, n = ndimage.label(mask[box])
    if n == 0:
        return None
    index = np.arange(1, n + 1)
    counts = np.bincount(labeled.ravel(), minlength=n + 1)[1:]
    peaks = np.asarray(ndimage.maximum(vol_hu[box], labeled, index=index), dtype=float).reshape(-1)
    weights = np.select([peaks >= 400, peaks >= 300, peaks >= 200, peaks >= 130], [4, 3, 2, 1], 0)
    voxel_vol = spacing[0] * spacing[1] * spacing[2] / 3.0
    scores = np.round(counts * voxel_vol * weights) * (counts > min_object_voxels)
    return dict(box=box, labeled=labeled, index=index, counts=counts, peaks=peaks, scores=scores)


def agatston_score(vol_hu, mask, spacing):
    les = lesion_scores(vol_hu, mask, spacing)
    if les is None:
        return 0, 0
    return int(les["scores"].sum()), int((les["scores"] > 0).sum())


class CalciumScorer:
    def __init__(self, model_path, device="cuda", batch_size=16):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.net = torch.jit.load(model_path, map_location=self.device).eval()
        self.batch_size = batch_size

    @torch.no_grad()
    def segment(self, vol):
        vol = np.ascontiguousarray(vol, dtype=np.float32)
        padded = np.zeros((SLICE_SIZE, SLICE_SIZE, vol.shape[2]), dtype=np.float32)
        h, w = min(SLICE_SIZE, vol.shape[0]), min(SLICE_SIZE, vol.shape[1])
        padded[:h, :w] = vol[:h, :w]
        x = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(1)
        mask = torch.empty((x.shape[0], SLICE_SIZE, SLICE_SIZE), dtype=torch.bool)
        for s in range(0, x.shape[0], self.batch_size):
            batch = x[s:s + self.batch_size].to(self.device)
            mask[s:s + batch.shape[0]] = (self.net(batch) > 0).squeeze(1).cpu()
        return mask.permute(1, 2, 0).numpy()[:vol.shape[0], :vol.shape[1]]

    def __call__(self, vol, spacing, stride=None):
        k = z_stride(spacing[2]) if stride is None else stride
        sub = np.asarray(vol[:, :, ::k], dtype=np.float32)
        spd = (spacing[0], spacing[1], spacing[2] * k)
        mask = self.segment(sub)
        score, n = agatston_score(sub, mask, spd)
        return dict(agatston=score, n_lesions=n, stride=k, effective_thickness_mm=spd[2], volume=sub, mask=mask,
                    spacing=spd)
