import os
import shutil
import subprocess
import tempfile

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from .calcium import lesion_scores

VESSELS = ["LM", "LAD", "LCx", "RCA"]


def to_nifti(arr, spacing):
    sx, sy, sz = spacing
    data = np.ascontiguousarray(np.transpose(arr, (1, 0, 2)).astype(np.int16))
    return nib.Nifti1Image(data, np.diag([-sx, -sy, sz, 1.0]))


def run_totalsegmentator(img, task, out_path, fast=False, roi=None):
    exe = shutil.which("TotalSegmentator")
    if exe is None:
        raise RuntimeError("TotalSegmentator is not on PATH")
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.nii.gz")
        nib.save(img, inp)
        cmd = [exe, "-i", inp, "-o", out_path, "-ta", task, "--ml", "-d", "gpu", "--nr_thr_resamp", "1",
               "--nr_thr_saving", "1"]
        if fast:
            cmd.append("--fast")
        if roi:
            cmd += ["-rs"] + roi
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=dict(os.environ, PYTHONIOENCODING="utf-8", LANG="C.UTF-8"))
        if p.returncode != 0:
            raise RuntimeError("TotalSegmentator failed: " + p.stderr[-400:])
    return np.asarray(nib.load(out_path).dataobj)


def segment_landmarks(arr, spacing, cache_dir, case_id):
    os.makedirs(cache_dir, exist_ok=True)
    f = os.path.join(cache_dir, f"{case_id}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["cor"].astype(bool), z["heart"].astype(bool), z["aorta"].astype(bool)
    img = to_nifti(arr, spacing)
    cor = run_totalsegmentator(img, "coronary_arteries", os.path.join(cache_dir, f"{case_id}_cor.nii.gz")) > 0
    tot = run_totalsegmentator(img, "total", os.path.join(cache_dir, f"{case_id}_tot.nii.gz"), fast=True,
                               roi=["heart", "aorta"])
    from totalsegmentator.map_to_binary import class_map
    inv = {v: k for k, v in class_map["total"].items()}
    heart, aorta = tot == inv["heart"], tot == inv["aorta"]
    np.savez_compressed(f, cor=cor.astype(np.uint8), heart=heart.astype(np.uint8), aorta=aorta.astype(np.uint8))
    for s in ("_cor", "_tot"):
        p = os.path.join(cache_dir, f"{case_id}{s}.nii.gz")
        if os.path.exists(p):
            os.remove(p)
    return cor, heart, aorta


def vessel_labels(cor, heart, aorta, spacing):
    sx, sy, sz = spacing
    lab = np.zeros(cor.shape, np.uint8)
    if not cor.any():
        return lab, {}
    d_cor = ndi.distance_transform_edt(~cor, sampling=spacing)
    root_mask = aorta & (d_cor <= 15.0)
    if root_mask.sum() < 50:
        root_mask = aorta & (d_cor <= 30.0)
    root = np.array(ndi.center_of_mass(root_mask)) if root_mask.any() else np.array(ndi.center_of_mass(aorta))
    hc = np.array(ndi.center_of_mass(heart)) if heart.any() else root
    xs, ys, zs = np.nonzero(cor)
    dx = (xs - root[0]) * sx
    dy = (ys - hc[1]) * sy
    d_root = np.sqrt(((xs - root[0]) * sx) ** 2 + ((ys - root[1]) * sy) ** 2 + ((zs - root[2]) * sz) ** 2)
    v = np.where(dx < -5.0, 4, np.where(dy < 0, 2, 3))
    v = np.where((d_root <= 12.0) & (v != 4), 1, v)
    lab[xs, ys, zs] = v
    return lab, dict(root=root.tolist(), heart_centre=hc.tolist())


def per_vessel_agatston(vol_hu, cac_mask, spacing_dec, stride, cor, vlab, spacing, heart=None, aorta=None,
                        landmarks=None, max_dist_mm=8.0):
    keys = VESSELS + ["aortic_wall", "non_coronary"]
    out = {v: dict(agatston=0, n_lesions=0, region_assigned=0) for v in keys}
    lesions = []
    les = lesion_scores(vol_hu, cac_mask, spacing_dec)
    if les is None:
        return out, lesions
    box = les["box"]
    coms = ndi.center_of_mass(cac_mask[box], les["labeled"], index=les["index"])
    d_cor = ndi.distance_transform_edt(~cor, sampling=spacing) if cor.any() else np.full(cor.shape, 1e9)
    ind = ndi.distance_transform_edt(~cor, sampling=spacing, return_distances=False, return_indices=True) if cor.any() else None
    d_ao = ndi.distance_transform_edt(~aorta, sampling=spacing) if aorta is not None and aorta.any() else None
    shell = ndi.binary_dilation(heart, iterations=int(round(10.0 / min(spacing)))) if heart is not None and heart.any() else None
    sx, sy, sz = spacing
    root = np.array(landmarks["root"]) if landmarks else None
    hc = np.array(landmarks["heart_centre"]) if landmarks else None
    for com, sc, pk, cnt in zip(coms, les["scores"], les["peaks"], les["counts"]):
        if sc <= 0:
            continue
        r, c, zdec = com[0] + box[0].start, com[1] + box[1].start, com[2] + box[2].start
        x = min(max(int(round(c)), 0), cor.shape[0] - 1)
        y = min(max(int(round(r)), 0), cor.shape[1] - 1)
        z = min(max(int(round(zdec * stride)), 0), cor.shape[2] - 1)
        dist, how = float(d_cor[x, y, z]), "tree"
        if d_ao is not None and d_ao[x, y, z] <= 3.0:
            v, how = "aortic_wall", "aorta"
        elif dist <= max_dist_mm and ind is not None and vlab[tuple(ind[:, x, y, z])] > 0:
            v = VESSELS[int(vlab[tuple(ind[:, x, y, z])]) - 1]
        elif shell is not None and shell[x, y, z] and root is not None:
            dx, dy = (x - root[0]) * sx, (y - hc[1]) * sy
            d_root = np.sqrt(((x - root[0]) * sx) ** 2 + ((y - root[1]) * sy) ** 2 + ((z - root[2]) * sz) ** 2)
            v, how = ("RCA" if dx < -5.0 else ("LM" if d_root <= 12.0 else ("LAD" if dy < 0 else "LCx"))), "region"
        else:
            v, how = "non_coronary", "outside"
        out[v]["agatston"] += int(sc)
        out[v]["n_lesions"] += 1
        out[v]["region_assigned"] += int(how == "region")
        lesions.append(dict(vessel=v, agatston=int(sc), peak_hu=float(pk), n_voxels=int(cnt), dist_to_tree_mm=round(dist, 1),
                            how=how))
    return out, lesions
