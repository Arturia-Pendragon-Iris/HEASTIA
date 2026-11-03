import numpy as np
from scipy import ndimage as ndi

from .config import SEG_THRESHOLD

VOX_ML = 1.5 / 1000.0
STRUCT = {"myocardium": 0, "la": 1, "lv": 2, "ra": 3, "rv": 4, "pa": 5, "aorta": 6, "ivc": 7}
VOL_RANGE = {"myocardium": (30, 400), "la": (10, 400), "lv": (20, 500), "ra": (10, 400), "rv": (20, 500),
             "pa": (5, 250), "aorta": (20, 600)}
DEPENDS = {"myocardium_": ["myocardium"], "wall_thickness": ["myocardium", "lv", "rv"],
           "myocardial_": ["myocardium", "lv"], "myo_lv": ["myocardium", "lv"], "la_": ["la"], "lv_": ["lv"],
           "ra_": ["ra"], "rv_": ["rv"], "pa_": ["pa"], "aorta_": ["aorta"], "ao_": ["aorta"],
           "aortic_calcium": ["aorta"], "ivc_": ["ivc"], "ctr_approx": ["la", "lv", "ra", "rv"],
           "total_chamber": ["la", "lv", "ra", "rv"], "right_left_heart": ["la", "lv", "ra", "rv"],
           "atrial_ventricular": ["la", "lv", "ra", "rv"], "rv_lv": ["rv", "lv"], "la_lv": ["la", "lv"],
           "ra_la": ["ra", "la"], "ra_rv": ["ra", "rv"], "pericardial_effusion": ["effusion", "myocardium", "lv"],
           "eat_": ["myocardium", "la", "lv", "ra", "rv"], "lung_": ["lungs"], "pleural": ["effusion"],
           "lul_": ["lungs"], "lll_": ["lungs"], "rul_": ["lungs"], "rml_": ["lungs"], "rll_": ["lungs"]}


def _largest_cc_frac(m):
    if m.sum() == 0:
        return 0.0
    lab, n = ndi.label(m)
    if n <= 1:
        return 1.0
    s = np.bincount(lab.ravel())[1:]
    return float(s.max() / s.sum())


def seg_quality(arr, cardiac, effusion):
    if cardiac is None:
        return dict(score=0.0, flags=["no_segmentation"], per_structure={},
                    failed_structures=list(STRUCT) + ["lungs", "effusion"])
    flags, per, failed = [], {}, set()
    masks = {k: cardiac[i] >= SEG_THRESHOLD for k, i in STRUCT.items()}
    lungs = (cardiac[8:13] >= SEG_THRESHOLD).any(0)
    for k, m in masks.items():
        vol = float(m.sum() * VOX_ML)
        cc = _largest_cc_frac(m)
        d = dict(volume_ml=round(vol, 1), largest_cc_frac=round(cc, 3), flags=[])
        lo, hi = VOL_RANGE.get(k, (0, 1e9))
        if vol < lo:
            d["flags"].append("too_small")
        if vol > hi:
            d["flags"].append("too_large")
        if cc < 0.8 and vol > 5:
            d["flags"].append("fragmented")
        if k in ("myocardium", "lv", "la", "ra", "rv", "aorta") and m.sum() > 200:
            hu = float(np.median(arr[m]))
            d["median_hu"] = round(hu, 1)
            if k == "myocardium" and not (10 <= hu <= 70):
                d["flags"].append("myocardial_hu_outside_10_70")
            if k != "myocardium" and not (0 <= hu <= 120):
                d["flags"].append("blood_pool_hu_implausible")
        if d["flags"]:
            failed.add(k)
        per[k] = d
    if masks["lv"].sum() > 0 and masks["myocardium"].sum() > 0:
        shell = ndi.binary_dilation(masks["lv"], iterations=2) & ~masks["lv"]
        cover = float((shell & masks["myocardium"]).sum() / max(shell.sum(), 1))
        per["lv_myocardium_cover"] = round(cover, 3)
        if cover < 0.25:
            flags.append("lv_not_wrapped_by_myocardium")
            failed.update(["lv", "myocardium"])
    heart = np.zeros_like(lungs)
    for k in ("myocardium", "la", "lv", "ra", "rv"):
        heart |= masks[k]
    if heart.sum() > 0:
        ov = float((heart & lungs).sum() / heart.sum())
        per["heart_lung_overlap"] = round(ov, 3)
        if ov > 0.05:
            flags.append("heart_lung_overlap")
            failed.update(["la", "lv", "ra", "rv", "myocardium"])
    lv_ = float(lungs.sum() * VOX_ML)
    per["lungs"] = dict(volume_ml=round(lv_, 1), largest_cc_frac=round(_largest_cc_frac(lungs), 3), flags=[])
    if lv_ < 800:
        per["lungs"]["flags"].append("too_small")
        failed.add("lungs")
    if effusion is not None:
        e = effusion[1] >= SEG_THRESHOLD
        per["effusion"] = dict(volume_ml=round(float(e.sum() * VOX_ML), 1), largest_cc_frac=round(_largest_cc_frac(e), 3),
                               flags=[])
        if e.sum() > 0 and heart.sum() > 0:
            far = e & ~ndi.binary_dilation(heart, iterations=8)
            if far.sum() / e.sum() > 0.5:
                per["effusion"]["flags"].append("effusion_far_from_heart")
                failed.add("effusion")
    else:
        failed.add("effusion")
    score = max(0.0, 1.0 - len(failed) / (len(STRUCT) + 2) - 0.1 * len(flags))
    return dict(score=round(score, 3), flags=flags, per_structure=per, failed_structures=sorted(failed))


def failed_features(segqc, feature_names):
    bad = set(segqc["failed_structures"])
    out = {}
    for f in feature_names:
        for pref, deps in DEPENDS.items():
            if f.startswith(pref) and any(d in bad for d in deps):
                out[f] = [d for d in deps if d in bad]
                break
    return out
