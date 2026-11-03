import numpy as np

from .config import SEG_THRESHOLD

QC_MIN_ML = dict(heart_myocardium=30, heart_atrium_left=10, heart_ventricle_left=20, heart_atrium_right=10,
                 heart_ventricle_right=20)
VOX_ML = 1.0 * 1.0 * 1.5 / 1000.0
CHEST_PARTS = ("CHEST", "THORAX", "LUNG", "HEART", "ABDOMEN", "CHESTABDOMEN")
NON_CHEST_SERIES = ("Cerebrum", "Head", "Brain", "Spine")


def qc_gate(meta, series, body_part, arr, cardiac, fov_extended=False, age_years=None):
    flags, hard = [], []
    bp = str(meta.get("BodyPartExamined", "") or "").upper()
    sd = str(series or "")
    rb = str(body_part or "").upper()
    if bp and bp not in CHEST_PARTS:
        hard.append(f"body_part_examined={bp}")
    if any(k in sd for k in NON_CHEST_SERIES):
        hard.append(f"series_not_chest:{sd.strip()}")
    if "CTA" in sd.upper() or "CTA" in rb or "CONTRAST" in rb or "ENHANCED" in rb:
        flags.append("possible_contrast_protocol")
    if rb and not any(k in rb for k in ("CHEST", "THORAX")):
        hard.append(f"body_part_not_chest:{rb}")
    if fov_extended:
        flags.append("fov_extended_chest_plus_abdomen")
    if age_years is not None and age_years == age_years and age_years < 18:
        flags.append(f"pediatric_{int(age_years)}y_outside_adult_reference")
    vols = {}
    if cardiac is None:
        hard.append("segmentation_missing")
    else:
        names = ["heart_myocardium", "heart_atrium_left", "heart_ventricle_left", "heart_atrium_right",
                 "heart_ventricle_right"]
        for i, name in enumerate(names):
            vols[name] = float((cardiac[i] >= SEG_THRESHOLD).sum() * VOX_ML)
        lung = (cardiac[8:13] >= SEG_THRESHOLD).any(0)
        vols["lung_total_ml"] = float(lung.sum() * VOX_ML)
        heart = (cardiac[0:5] >= SEG_THRESHOLD).any(0)
        if heart.any():
            zz = np.where(heart.any(axis=(0, 1)))[0]
            yy = np.where(heart.any(axis=(0, 2)))[0]
            xx = np.where(heart.any(axis=(1, 2)))[0]
            if zz.min() <= 1 or zz.max() >= arr.shape[2] - 2:
                flags.append("heart_touches_si_border")
            if yy.min() <= 1 or yy.max() >= arr.shape[1] - 2 or xx.min() <= 1 or xx.max() >= arr.shape[0] - 2:
                flags.append("heart_touches_inplane_border")
        for k, mn in QC_MIN_ML.items():
            if vols.get(k, 0) < mn:
                hard.append(f"seg_qc_{k}_{vols.get(k, 0):.0f}ml<{mn}")
        if vols["lung_total_ml"] < 800:
            hard.append(f"lungs_too_small_{vols['lung_total_ml']:.0f}ml")
        elif vols["lung_total_ml"] < 1500:
            flags.append(f"small_lungs_{vols['lung_total_ml']:.0f}ml")
        for name, ch in [("aorta", 6), ("lv", 2)]:
            m = cardiac[ch] >= SEG_THRESHOLD
            if m.sum() > 200:
                hu = float(np.median(arr[m]))
                vols[f"{name}_median_hu"] = hu
                if hu > 150:
                    flags.append(f"contrast_enhanced_{name}_median_hu_{hu:.0f}")
    passed = not hard
    return dict(passed=passed, hard_failures=hard, flags=flags, volumes_ml=vols,
                score=float(max(0.0, 1.0 - 0.15 * len(flags))) if passed else 0.0)
