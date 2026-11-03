import re

import numpy as np
from scipy import ndimage as ndi

from .config import SEG_THRESHOLD

UNRELIABLE_UNDER = {
    "contrast_enhanced": ["myocardium_hu", "pericardial_effusion_hu", "pleural_effusion_hu", "aortic_calcium", "eat_",
                          "lung_hu", "agatston"],
    "thick_slice": ["wall_thickness", "aortic_calcium", "myocardium_hu", "pericardial_effusion_hu", "septal", "freewall",
                    "myo_lv_interface"],
    "high_noise": ["myocardium_hu", "pericardial_effusion_hu", "pleural_effusion_hu", "lung_hu",
                   "eat_shell_fat_fraction", "wall_thickness"],
    "moderate_noise": ["myocardium_hu_skew", "myocardium_hu_kurtosis", "pericardial_effusion_hu"],
    "sharp_kernel": ["myocardium_hu", "pericardial_effusion_hu", "eat_shell_fat_fraction", "aortic_calcium_max_hu"],
}


def kernel_class(series):
    s = str(series or "")
    if re.search(r"B7\d|B6\d|Bl5\d|Bl6\d|I7\d|FC5|FC8|LUNG|BONE|YB|YC", s, re.I):
        return "sharp"
    if re.search(r"B3\d|B4\d|Br4\d|Br3\d|I3\d|I4\d|FC0|FC1|SOFT|STND|STANDARD|Qr", s, re.I):
        return "soft"
    return "unknown"


def slice_thickness(meta, value=None):
    if value is not None and value == value:
        return float(value)
    res = meta.get("Resolution") or meta.get("spacing")
    if res is not None and len(res) == 3:
        return float(res[2])
    st = meta.get("SliceThickness")
    return float(st) if st is not None else float("nan")


def image_quality(hu, cardiac, series, meta, thickness):
    flags, q = [], {}
    q["slice_thickness_mm"] = thickness
    q["kernel"] = kernel_class(series)
    if np.isfinite(thickness) and thickness >= 3.0:
        flags.append(f"thick_slice_{thickness:g}mm")
    if q["kernel"] == "sharp":
        flags.append("sharp_kernel")
    n_metal = int((hu > 3000).sum())
    q["n_voxels_gt_3000hu"] = n_metal
    if n_metal > 200:
        flags.append("metal_or_extreme_values")
    noise = None
    if cardiac is not None:
        lv = ndi.binary_erosion(cardiac[2] >= SEG_THRESHOLD, iterations=3)
        if lv.sum() > 500:
            v = hu.astype(np.float32)
            noise = round(float((v - ndi.uniform_filter(v, size=5))[lv].std()), 1)
    q["noise_hu"] = noise
    if noise is not None:
        if noise > 40:
            flags.append(f"high_noise_{noise:.0f}hu")
        elif noise > 25:
            flags.append(f"moderate_noise_{noise:.0f}hu")
    score = 1.0
    for f in flags:
        score -= 0.35 if (f.startswith("high_noise") or f.startswith("thick")) else 0.15
    return dict(score=round(max(0.0, score), 3), flags=flags, metrics=q)


def unreliable_features(flags, feature_names):
    out = {}
    for flag in flags:
        key = next((k for k in UNRELIABLE_UNDER if flag.startswith(k)), None)
        if not key:
            continue
        for f in feature_names:
            if any(p in f for p in UNRELIABLE_UNDER[key]):
                out.setdefault(f, []).append(flag)
    return out
