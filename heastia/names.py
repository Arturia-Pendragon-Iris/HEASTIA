import re

LABEL = {"healthy": "No cardiac abnormality", "cardiomegaly": "Cardiomegaly", "pericardial_effusion": "Pericardial effusion",
         "cad": "Coronary artery disease", "hypertension": "Hypertensive heart remodeling",
         "hcm": "Hypertrophic cardiomyopathy", "dcm": "Dilated cardiomyopathy", "myocarditis": "Myocarditis",
         "pericarditis": "Pericarditis"}
ORGAN = {"myocardium": "Myocardium", "chambers": "Cardiac chambers", "pericardium": "Pericardium",
         "aorta_coronary": "Aorta & coronaries", "pulmonary_vessels": "Pulmonary vessels", "lungs": "Lungs",
         "aorta_coronary:ai_cac": "Coronary calcium (AI-CAC)", "FM": "Foundation model"}
STATUS = {"supported": "Supported", "supported_after_round2": "Supported after round 2", "conflicted": "Conflicting",
          "insufficient": "Insufficient evidence", "refuted": "Not supported", "support": "support", "refute": "oppose",
          "indeterminate": "indeterminate", "measured": "measured", "not_measurable": "not measurable",
          "qc_failed": "QC failed", "imputed": "imputed", "further_workup": "Further work-up advised",
          "attention": "Attention", "normal": "No abnormality", "abstain": "Abstain", "high": "high", "low": "low",
          "ideal": "ideal", "evidence_enhancing": "evidence-enhancing", "pass": "pass", "degraded": "degraded"}
CONFLICT = {"evidence": "Evidence conflict", "attention": "Attention conflict"}
ACTION = {"call_pair": "Discriminating pair", "remeasure_strict_qc": "Re-measure under strict QC",
          "qc_recheck_attention": "Attention re-check", "per_vessel_calcium": "Per-vessel coronary calcium",
          "audit_slice": "Slice audit (Consultant re-measurement)"}
STRUCT = {"la": "LA", "lv": "LV", "ra": "RA", "rv": "RV", "aorta": "Aortic", "pa": "PA", "myocardium": "Myocardial"}
SHAPE = {"MeshVolume": "volume", "VoxelVolume": "voxel volume", "SurfaceArea": "surface area",
         "SurfaceVolumeRatio": "SA:V ratio", "Sphericity": "sphericity", "Maximum3DDiameter": "max 3D diameter",
         "Maximum2DDiameterSlice": "max axial diameter", "Maximum2DDiameterColumn": "max coronal diameter",
         "Maximum2DDiameterRow": "max sagittal diameter", "MajorAxisLength": "major axis", "MinorAxisLength": "minor axis",
         "LeastAxisLength": "least axis", "Elongation": "elongation", "Flatness": "flatness"}
HU = {"mean": "HU mean", "median": "HU median", "p10": "HU p10", "p90": "HU p90", "iqr": "HU IQR", "std": "HU SD",
      "mad": "HU MAD", "skew": "HU skewness", "kurtosis": "HU kurtosis", "n_voxels": "voxel count"}
EXPLICIT = {
    "myocardium_volume_ml": "Myocardial volume", "la_volume_ml": "LA volume", "lv_volume_ml": "LV volume",
    "ra_volume_ml": "RA volume", "rv_volume_ml": "RV volume", "pa_volume_ml": "PA volume", "aorta_volume_ml": "Aortic volume",
    "ivc_volume_ml": "IVC volume", "lul_volume_ml": "LUL volume", "lll_volume_ml": "LLL volume", "rul_volume_ml": "RUL volume",
    "rml_volume_ml": "RML volume", "rll_volume_ml": "RLL volume", "rv_lv_volume_ratio": "RV/LV volume ratio",
    "la_lv_volume_ratio": "LA/LV volume ratio", "ra_la_volume_ratio": "RA/LA volume ratio",
    "ra_rv_volume_ratio": "RA/RV volume ratio", "atrial_ventricular_ratio": "Atrial/ventricular volume ratio",
    "right_left_heart_ratio": "Right/left heart volume ratio", "total_chamber_volume_ml": "Total chamber volume",
    "myocardial_mass_g": "Myocardial mass", "myocardial_lv_ratio": "Myocardium/LV ratio",
    "myo_lv_interface_area_mm2": "Myocardium–LV interface area", "mean_wall_thickness_mm": "Mean wall thickness",
    "pa_max_axial_area_mm2": "PA max axial area", "pa_max_axial_equiv_diam_mm": "PA max axial equivalent diameter",
    "ao_max_axial_area_mm2": "Aortic max axial area", "ao_max_axial_equiv_diam_mm": "Aortic max axial equivalent diameter",
    "pa_ao_area_ratio": "PA/Ao area ratio", "pa_ao_diameter_ratio": "PA/Ao diameter ratio", "lung_left_ml": "Left lung volume",
    "lung_right_ml": "Right lung volume", "lung_total_ml": "Total lung volume", "lung_lr_ratio": "Left/right lung ratio",
    "pericardial_effusion_ml": "Pericardial effusion volume",
    "pericardial_effusion_n_components": "Pericardial effusion components",
    "pericardial_effusion_largest_ml": "Largest effusion component", "pleural_effusion_left_ml": "Left pleural effusion",
    "pleural_effusion_right_ml": "Right pleural effusion", "pleural_effusion_total_ml": "Total pleural effusion",
    "wall_thickness_p10_mm": "LV wall thickness p10", "wall_thickness_p50_mm": "LV wall thickness median",
    "wall_thickness_p90_mm": "LV wall thickness p90", "wall_thickness_p95_mm": "LV wall thickness p95",
    "wall_thickness_max_mm": "LV wall thickness max", "wall_thickness_cv": "LV wall thickness CV",
    "wall_thickness_septal_p50_mm": "Septal thickness median", "wall_thickness_septal_p95_mm": "Septal thickness p95",
    "wall_thickness_freewall_p50_mm": "Free-wall thickness median", "wall_thickness_freewall_p95_mm": "Free-wall thickness p95",
    "septal_freewall_ratio_p95": "Septal/free-wall thickness ratio", "aortic_calcium_volume_ml": "Aortic calcium volume",
    "aortic_calcium_voxel_fraction": "Aortic calcium fraction", "aortic_calcium_n_components": "Aortic calcium components",
    "aortic_calcium_max_hu": "Aortic calcium max HU", "ctr_approx": "CTR (approx.)",
    "agatston": "Coronary calcium score (Agatston)", "agatston_LM": "LM calcium score", "agatston_LAD": "LAD calcium score",
    "agatston_LCx": "LCx calcium score", "agatston_RCA": "RCA calcium score",
    "agatston_non_coronary": "Non-coronary calcium (aortic wall / annulus)",
    "lung_frac_below_950hu": "Lung fraction < −950 HU (emphysema)", "lung_frac_below_910hu": "Lung fraction < −910 HU",
    "lung_frac_above_600hu": "Lung fraction > −600 HU (congestion/consolidation)",
    "lung_frac_above_500hu": "Lung fraction > −500 HU", "lung_lower_upper_hu_diff": "Lower–upper lung HU difference",
    "lung_left_right_hu_diff": "Left–right lung HU difference", "eat_volume_ml_approx": "Epicardial fat volume (approx.)",
    "eat_shell_fat_fraction": "Pericardial shell fat fraction",
    "pericardial_effusion_surface_coverage": "Effusion surface coverage",
    "myocardium_hu_mean_strict": "Myocardial HU mean (strict erosion)",
    "myocardium_hu_std_strict": "Myocardial HU SD (strict erosion)",
    "myocardium_hu_p10_strict": "Myocardial HU p10 (strict erosion)",
    "myocardium_hu_iqr_strict": "Myocardial HU IQR (strict erosion)",
    "coverage_fixed": "Effusion surface coverage (corrected)", "ctr_midventricular": "CTR (mid-ventricular slice)",
    "heart_width_mm": "Cardiac width", "thorax_width_mm": "Thoracic width",
}
HU_BASE = {"myocardium": "Myocardial", "lung": "Lung", "pericardial_effusion": "Pericardial effusion",
           "pleural_effusion": "Pleural effusion"}
BOUNDARY = {"hcm": "Non-gated non-contrast CT cannot measure septal asymmetry; imaging alone cannot separate HCM from "
                   "hypertensive remodeling. Echocardiography and blood-pressure history decide.",
            "hypertension": "Imaging shows remodeling only (LV mass, wall thickness, aortic diameter); hypertension is a "
                            "clinical diagnosis. Blood-pressure history decides."}
TIER = {"low": "Low risk", "medium": "Intermediate risk", "high": "High risk"}
REL_TIER = {"High": "High (confirmable)", "Moderate": "Moderate (review advised)", "Low": "Low (physician review required)"}
REL_REASON = {"concordant": "all evidence terms concordant", "fm_only": "image-level (FM) evidence only, no measurement readout",
              "conflict": "FM and measurement readout point in opposite directions",
              "single_source": "conclusion rests on a single evidence term",
              "measurement_not_reproducible": "key readout measurement not reproducible on re-measurement; reliability "
                                              "capped at Moderate"}
VERDICT = {"verified": "reproducible, readout retained", "not_reproducible": "not reproducible, reliability downgraded",
           "not_measurable": "could not be re-measured"}


def feature_name(f):
    if f in EXPLICIT:
        return EXPLICIT[f]
    m = re.match(r"^(la|lv|ra|rv|aorta|pa|myocardium)_(\w+)$", f)
    if m and m.group(2) in SHAPE:
        return f"{STRUCT[m.group(1)]} {SHAPE[m.group(2)]}"
    m = re.match(r"^(myocardium|lung|pericardial_effusion|pleural_effusion)_hu_(\w+)$", f)
    if m and m.group(2) in HU:
        return f"{HU_BASE[m.group(1)]} {HU[m.group(2)]}"
    return f


def unit_display(value, unit):
    if unit == "mm³" and value is not None:
        return value / 1000.0, "mL"
    return value, unit


def T(table, key, default=None):
    v = table.get(key)
    return (default if default is not None else key) if v is None else v
