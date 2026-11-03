import numpy as np
from scipy import ndimage
from scipy.stats import kurtosis, skew

SPACING = (1.0, 1.0, 1.5)
VOX_ML = float(np.prod(SPACING)) / 1000.0
CARDIAC_CH = {"myocardium": 0, "la": 1, "lv": 2, "ra": 3, "rv": 4, "pa": 5, "aorta": 6, "ivc": 7, "lul": 8, "lll": 9,
              "rul": 10, "rml": 11, "rll": 12}
LOBES = ("lul", "lll", "rul", "rml", "rll")
SHAPE_STRUCTS = ["la", "lv", "ra", "rv", "aorta", "pa", "myocardium"]
SHAPE_FEATURES = ["MeshVolume", "VoxelVolume", "SurfaceArea", "SurfaceVolumeRatio", "Sphericity", "Maximum3DDiameter",
                  "Maximum2DDiameterSlice", "Maximum2DDiameterColumn", "Maximum2DDiameterRow", "MajorAxisLength",
                  "MinorAxisLength", "LeastAxisLength", "Elongation", "Flatness"]
MIN_VOXELS = 20
CALCIUM_HU = 130
FAT_HU = (-190, -30)
THRESHOLD = 128


def largest_cc(mask):
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    return lab == (np.bincount(lab.ravel())[1:].argmax() + 1)


def shape_features(mask):
    import SimpleITK as sitk
    from radiomics import shape
    img = sitk.GetImageFromArray(np.zeros(mask.shape[::-1], np.int8))
    img.SetSpacing(SPACING)
    msk = sitk.GetImageFromArray(np.ascontiguousarray(mask.transpose(2, 1, 0)).astype(np.uint8))
    msk.SetSpacing(SPACING)
    sf = shape.RadiomicsShape(img, msk)
    for name in SHAPE_FEATURES:
        sf.enableFeatureByName(name)
    out = sf.execute()
    return {k: float(out[k]) for k in SHAPE_FEATURES}


def axial_max_area(mask):
    best = max((float(mask[:, :, k].sum()) * SPACING[0] * SPACING[1] for k in range(mask.shape[2])), default=0.0)
    return best, 2.0 * np.sqrt(best / np.pi)


def interface_area(a, b):
    area = 0.0
    for ax, face in ((0, SPACING[1] * SPACING[2]), (1, SPACING[0] * SPACING[2]), (2, SPACING[0] * SPACING[1])):
        sa, sb = np.swapaxes(a, 0, ax), np.swapaxes(b, 0, ax)
        area += float(((sa[:-1] & sb[1:]) | (sb[:-1] & sa[1:])).sum()) * face
    return area


def geometry_features(cardiac, effusion):
    rec = {}
    masks = {}
    for name, ch in CARDIAC_CH.items():
        m = cardiac[ch] >= THRESHOLD
        masks[name] = m if name in LOBES else largest_cc(m)
    for s in SHAPE_STRUCTS:
        if masks[s].sum() * VOX_ML >= 1.0:
            for k, v in shape_features(masks[s]).items():
                rec[f"{s}_{k}"] = v
    vol = {n: float(m.sum()) * VOX_ML for n, m in masks.items()}
    for n, v in vol.items():
        rec[f"{n}_volume_ml"] = v
    lv, la, rv, ra = vol["lv"], vol["la"], vol["rv"], vol["ra"]
    if lv > 0:
        rec["rv_lv_volume_ratio"] = rv / lv
        rec["la_lv_volume_ratio"] = la / lv
    if la > 0:
        rec["ra_la_volume_ratio"] = ra / la
    if rv > 0:
        rec["ra_rv_volume_ratio"] = ra / rv
    if lv + rv > 0:
        rec["atrial_ventricular_ratio"] = (la + ra) / (lv + rv)
    if la + lv > 0:
        rec["right_left_heart_ratio"] = (ra + rv) / (la + lv)
    rec["total_chamber_volume_ml"] = la + lv + ra + rv
    rec["myocardial_mass_g"] = vol["myocardium"] * 1.05
    if lv > 0:
        rec["myocardial_lv_ratio"] = vol["myocardium"] / lv
    a_int = interface_area(masks["myocardium"], masks["lv"])
    if a_int > 0:
        rec["myo_lv_interface_area_mm2"] = a_int
        rec["mean_wall_thickness_mm"] = vol["myocardium"] * 1000.0 / a_int
    pa_area, pa_d = axial_max_area(masks["pa"])
    ao_area, ao_d = axial_max_area(masks["aorta"])
    rec.update(pa_max_axial_area_mm2=pa_area, pa_max_axial_equiv_diam_mm=pa_d, ao_max_axial_area_mm2=ao_area,
               ao_max_axial_equiv_diam_mm=ao_d)
    if ao_area > 0:
        rec["pa_ao_area_ratio"] = pa_area / ao_area
        rec["pa_ao_diameter_ratio"] = pa_d / ao_d
    left, right = vol["lul"] + vol["lll"], vol["rul"] + vol["rml"] + vol["rll"]
    rec.update(lung_left_ml=left, lung_right_ml=right, lung_total_ml=left + right)
    if right > 0:
        rec["lung_lr_ratio"] = left / right
    peri = effusion[1] >= THRESHOLD
    rec["pericardial_effusion_ml"] = float(peri.sum()) * VOX_ML
    if peri.any():
        lab, _ = ndimage.label(peri)
        sizes = np.bincount(lab.ravel())[1:]
        rec["pericardial_effusion_n_components"] = int((sizes * VOX_ML >= 1.0).sum())
        rec["pericardial_effusion_largest_ml"] = float(sizes.max()) * VOX_ML
    pleu = effusion[0] >= THRESHOLD
    left_ml = right_ml = 0.0
    if pleu.any():
        lab, n = ndimage.label(pleu)
        mid = pleu.shape[1] // 2
        for i in range(1, n + 1):
            comp = lab == i
            v = float(comp.sum()) * VOX_ML
            if v < 1.0:
                continue
            if np.where(comp)[1].mean() >= mid:
                left_ml += v
            else:
                right_ml += v
    rec.update(pleural_effusion_left_ml=left_ml, pleural_effusion_right_ml=right_ml,
               pleural_effusion_total_ml=left_ml + right_ml)
    return rec


def hu_stats(values, prefix):
    if values.size < MIN_VOXELS:
        return {}
    v = values.astype(np.float64)
    return {f"{prefix}_hu_mean": float(v.mean()), f"{prefix}_hu_median": float(np.median(v)),
            f"{prefix}_hu_p10": float(np.percentile(v, 10)), f"{prefix}_hu_p90": float(np.percentile(v, 90)),
            f"{prefix}_hu_iqr": float(np.percentile(v, 75) - np.percentile(v, 25)), f"{prefix}_hu_std": float(v.std()),
            f"{prefix}_hu_mad": float(np.median(np.abs(v - np.median(v)))), f"{prefix}_hu_skew": float(skew(v)),
            f"{prefix}_hu_kurtosis": float(kurtosis(v)), f"{prefix}_hu_n_voxels": int(v.size)}


def wall_thickness(myo, rv, lv):
    if myo.sum() < MIN_VOXELS:
        return {}
    loc = np.where(myo | rv | lv)
    pad = 15
    sl = tuple(slice(max(int(a.min()) - pad, 0), min(int(a.max()) + pad + 1, s)) for a, s in zip(loc, myo.shape))
    myo, rv, lv = myo[sl], rv[sl], lv[sl]
    local = 2.0 * ndimage.distance_transform_edt(myo, sampling=SPACING)[myo]
    rec = {"wall_thickness_p10_mm": float(np.percentile(local, 10)), "wall_thickness_p50_mm": float(np.percentile(local, 50)),
           "wall_thickness_p90_mm": float(np.percentile(local, 90)), "wall_thickness_p95_mm": float(np.percentile(local, 95)),
           "wall_thickness_max_mm": float(local.max()),
           "wall_thickness_cv": float(local.std() / local.mean()) if local.mean() > 0 else np.nan}
    outside = ~(myo | rv | lv)
    to_rv = ndimage.distance_transform_edt(~rv, sampling=SPACING)
    to_out = ndimage.distance_transform_edt(~outside, sampling=SPACING)
    septal = to_rv[myo] < to_out[myo]
    for name, sel in (("septal", septal), ("freewall", ~septal)):
        vals = local[sel]
        if vals.size >= MIN_VOXELS:
            rec[f"wall_thickness_{name}_p50_mm"] = float(np.percentile(vals, 50))
            rec[f"wall_thickness_{name}_p95_mm"] = float(np.percentile(vals, 95))
    if rec.get("wall_thickness_freewall_p95_mm", 0) > 0 and "wall_thickness_septal_p95_mm" in rec:
        rec["septal_freewall_ratio_p95"] = rec["wall_thickness_septal_p95_mm"] / rec["wall_thickness_freewall_p95_mm"]
    return rec


def aortic_calcium(ct, aorta):
    if aorta.sum() < MIN_VOXELS:
        return {}
    calc = aorta & (ct >= CALCIUM_HU)
    n_vox = int(calc.sum())
    rec = {"aortic_calcium_volume_ml": n_vox * VOX_ML, "aortic_calcium_voxel_fraction": n_vox / float(aorta.sum())}
    if n_vox > 0:
        rec["aortic_calcium_n_components"] = int(ndimage.label(calc)[1])
        rec["aortic_calcium_max_hu"] = float(ct[calc].max())
    return rec


def eat_volume(ct, heart, exclude):
    shell = ndimage.binary_dilation(heart, iterations=7) & ~heart & ~exclude
    if shell.sum() < MIN_VOXELS:
        return {}
    fat = shell & (ct >= FAT_HU[0]) & (ct <= FAT_HU[1])
    return {"eat_volume_ml_approx": float(fat.sum()) * VOX_ML, "eat_shell_fat_fraction": float(fat.sum()) / float(shell.sum())}


def pericardial_coverage(heart, peri):
    if heart.sum() < MIN_VOXELS:
        return {}
    surface = heart & ~ndimage.binary_erosion(heart, iterations=1)
    if surface.sum() < MIN_VOXELS:
        return {}
    touching = surface & ndimage.binary_dilation(peri, iterations=1)
    return {"pericardial_effusion_surface_coverage": float(touching.sum()) / float(surface.sum())}


def approx_ctr(ct, heart):
    best_k, best_w = None, 0
    for k in range(heart.shape[2]):
        row = heart[:, :, k].any(0)
        if not row.any():
            continue
        idx = np.where(row)[0]
        if idx[-1] - idx[0] + 1 > best_w:
            best_w, best_k = idx[-1] - idx[0] + 1, k
    if best_k is None:
        return {}
    body = ndimage.binary_fill_holes(ct[:, :, best_k] > -500).any(0)
    if not body.any():
        return {}
    idx = np.where(body)[0]
    width = (idx[-1] - idx[0] + 1) * SPACING[1]
    return {"ctr_approx": best_w * SPACING[1] / width} if width > 0 else {}


def intensity_features(ct, cardiac, effusion):
    rec = {}
    m = lambda n: cardiac[CARDIAC_CH[n]] >= THRESHOLD
    myo, lv, rv, aorta = m("myocardium"), m("lv"), m("rv"), m("aorta")
    heart = m("la") | lv | m("ra") | rv | myo
    rec.update(hu_stats(ct[ndimage.binary_erosion(myo, iterations=1)], "myocardium"))
    rec.update(wall_thickness(myo, rv, lv))
    rec.update(aortic_calcium(ct, aorta))
    rec.update(approx_ctr(ct, heart))
    lung = np.zeros_like(myo)
    for n in LOBES:
        lung |= m(n)
    lung_hu = ct[lung].astype(np.float64)
    if lung_hu.size >= MIN_VOXELS:
        rec.update(hu_stats(lung_hu, "lung"))
        rec["lung_frac_below_950hu"] = float((lung_hu < -950).mean())
        rec["lung_frac_below_910hu"] = float((lung_hu < -910).mean())
        rec["lung_frac_above_600hu"] = float((lung_hu > -600).mean())
        rec["lung_frac_above_500hu"] = float((lung_hu > -500).mean())
        zs = np.where(lung.any((0, 1)))[0]
        if len(zs) > 4:
            mid = zs[len(zs) // 2]
            z = np.arange(ct.shape[2])[None, None, :]
            lo, hi = ct[lung & (z < mid)], ct[lung & (z >= mid)]
            if lo.size >= MIN_VOXELS and hi.size >= MIN_VOXELS:
                rec["lung_lower_upper_hu_diff"] = float(lo.mean() - hi.mean())
        x = np.arange(ct.shape[1])[None, :, None]
        left, right = ct[lung & (x >= ct.shape[1] // 2)], ct[lung & (x < ct.shape[1] // 2)]
        if left.size >= MIN_VOXELS and right.size >= MIN_VOXELS:
            rec["lung_left_right_hu_diff"] = float(left.mean() - right.mean())
    rec.update(eat_volume(ct, heart, exclude=lung | aorta))
    peri = effusion[1] >= THRESHOLD
    rec.update(hu_stats(ct[peri], "pericardial_effusion"))
    rec.update(pericardial_coverage(heart, peri))
    rec.update(hu_stats(ct[effusion[0] >= THRESHOLD], "pleural_effusion"))
    return rec


def case_features(ct, cardiac, effusion):
    rec = geometry_features(cardiac, effusion)
    rec.update(intensity_features(ct, cardiac, effusion))
    return rec
