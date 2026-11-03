LABELS = ["healthy", "cardiomegaly", "pericardial_effusion", "cad", "hypertension", "hcm", "dcm",
          "myocarditis", "pericarditis"]
DISEASES = [l for l in LABELS if l != "healthy"]

COMPOSITES = {
    "cardiomegaly": ("cardiomegaly", ["la_MeshVolume", "lv_MeshVolume", "ra_MeshVolume", "rv_MeshVolume",
                                      "ctr_approx", "lv_Sphericity", "lung_frac_above_600hu",
                                      "pleural_effusion_total_ml"]),
    "dcm": ("dcm", ["lv_MeshVolume", "rv_MeshVolume", "lv_Sphericity", "la_MeshVolume", "myocardial_lv_ratio",
                    "lung_frac_above_600hu", "pleural_effusion_total_ml"]),
    "pericardial_effusion": ("pericardial_effusion", ["pericardial_effusion_ml",
                                                      "pericardial_effusion_surface_coverage",
                                                      "pericardial_effusion_hu_mean", "lung_hu_std",
                                                      "la_MeshVolume", "atrial_ventricular_ratio",
                                                      "ra_rv_volume_ratio", "ctr_approx",
                                                      "pa_SurfaceVolumeRatio"]),
    "cad_secondary": ("cad", ["aorta_SurfaceVolumeRatio", "eat_volume_ml_approx", "aortic_calcium_max_hu",
                              "wall_thickness_cv", "rv_volume_ml", "myocardium_SurfaceArea"]),
    "hypertension": ("hypertension", ["myocardial_mass_g", "aorta_Maximum2DDiameterSlice",
                                      "aortic_calcium_volume_ml", "aorta_SurfaceVolumeRatio",
                                      "myocardium_hu_std", "myocardium_hu_p10", "ra_la_volume_ratio"]),
    "hcm": ("hcm", ["la_MeshVolume", "wall_thickness_p95_mm", "myocardial_lv_ratio", "rv_lv_volume_ratio",
                    "ctr_approx", "myocardium_hu_p10", "myocardium_SurfaceArea"]),
    "pericarditis": ("pericarditis", ["pericardial_effusion_ml", "pericardial_effusion_surface_coverage",
                                      "eat_shell_fat_fraction", "pericardial_effusion_hu_mean",
                                      "atrial_ventricular_ratio", "ra_rv_volume_ratio", "ctr_approx",
                                      "lv_MeshVolume", "pleural_effusion_total_ml"]),
    "myocarditis": ("myocarditis", ["myocardium_hu_mean", "myocardium_hu_std", "myocardium_hu_iqr",
                                    "myocardium_Sphericity", "wall_thickness_p50_mm",
                                    "wall_thickness_septal_p95_mm", "eat_shell_fat_fraction",
                                    "pericardial_effusion_ml", "ivc_volume_ml", "aortic_calcium_voxel_fraction"]),
    "general_abnormal": ("healthy", ["myocardium_Sphericity", "myocardium_hu_p90", "myocardium_hu_skew",
                                     "myocardium_hu_kurtosis", "pa_ao_diameter_ratio", "right_left_heart_ratio",
                                     "myo_lv_interface_area_mm2", "pericardial_effusion_ml",
                                     "aortic_calcium_volume_ml", "eat_volume_ml_approx", "ctr_approx",
                                     "lung_frac_above_600hu"]),
}
READOUT_LABEL = {k: v[0] for k, v in COMPOSITES.items()}
COMPOSITE_OF = {v[0]: k for k, v in COMPOSITES.items()}
READOUT_FEATURES = {v[0]: list(v[1]) for v in COMPOSITES.values()}
INVERTED_COMPOSITES = {"general_abnormal"}

READOUT_VERDICT = {"cardiomegaly": "ideal", "dcm": "ideal", "cad_secondary": "ideal", "hcm": "ideal",
                   "pericarditis": "ideal", "myocarditis": "ideal", "cad_aicac": "ideal",
                   "pericardial_effusion": "evidence_enhancing", "hypertension": "evidence_enhancing",
                   "general_abnormal": "evidence_enhancing"}

DIRECTION_OVERRIDE = {("myocardial_mass_g", "hypertension"): 1, ("aorta_Maximum2DDiameterSlice", "hypertension"): 1,
                      ("wall_thickness_p95_mm", "hcm"): 1, ("lv_Sphericity", "dcm"): 1}

RECON_FRAC = {"healthy": 0.98, "cardiomegaly": 0.99, "pericardial_effusion": 1.00, "cad": 1.00, "hypertension": 1.01,
              "dcm": 0.95, "pericarditis": 0.92, "hcm": 0.87, "myocarditis": 0.77}

CHAMBERS = ["la", "lv", "ra", "rv"]
SHAPE = ["MeshVolume", "SurfaceArea", "SurfaceVolumeRatio", "Sphericity", "Maximum3DDiameter", "MajorAxisLength",
         "MinorAxisLength", "Elongation", "Flatness"]


def _shape(prefix):
    return [f"{prefix}_{s}" for s in SHAPE]


ORGAN_FEATURES = {
    "myocardium": _shape("myocardium")
    + [f"myocardium_hu_{s}" for s in ["mean", "median", "p10", "p90", "iqr", "std", "skew", "kurtosis"]]
    + ["wall_thickness_p10_mm", "wall_thickness_p50_mm", "wall_thickness_p90_mm", "wall_thickness_p95_mm",
       "wall_thickness_max_mm", "wall_thickness_cv", "wall_thickness_septal_p50_mm", "wall_thickness_septal_p95_mm",
       "wall_thickness_freewall_p50_mm", "wall_thickness_freewall_p95_mm", "myocardial_mass_g",
       "myocardial_lv_ratio", "myo_lv_interface_area_mm2"],
    "chambers": sum([_shape(c) for c in CHAMBERS], [])
    + ["rv_lv_volume_ratio", "la_lv_volume_ratio", "ra_la_volume_ratio", "ra_rv_volume_ratio",
       "atrial_ventricular_ratio", "right_left_heart_ratio", "total_chamber_volume_ml", "ctr_approx", "ivc_volume_ml"],
    "pericardium": ["pericardial_effusion_ml", "pericardial_effusion_n_components", "pericardial_effusion_largest_ml",
                    "pericardial_effusion_surface_coverage"]
    + [f"pericardial_effusion_hu_{s}" for s in ["mean", "median", "p10", "p90", "std"]]
    + ["eat_volume_ml_approx", "eat_shell_fat_fraction"],
    "aorta_coronary": _shape("aorta")
    + ["aorta_Maximum2DDiameterSlice", "ao_max_axial_area_mm2", "ao_max_axial_equiv_diam_mm",
       "aortic_calcium_volume_ml", "aortic_calcium_voxel_fraction", "aortic_calcium_n_components",
       "aortic_calcium_max_hu"],
    "pulmonary_vessels": _shape("pa") + ["pa_max_axial_area_mm2", "pa_max_axial_equiv_diam_mm", "pa_ao_area_ratio",
                                         "pa_ao_diameter_ratio"],
    "lungs": ["lung_left_ml", "lung_right_ml", "lung_total_ml", "lung_lr_ratio", "lul_volume_ml", "lll_volume_ml",
              "rul_volume_ml", "rml_volume_ml", "rll_volume_ml", "lung_hu_mean", "lung_hu_std",
              "lung_frac_below_950hu", "lung_frac_below_910hu", "lung_frac_above_600hu", "lung_frac_above_500hu",
              "lung_lower_upper_hu_diff", "lung_left_right_hu_diff", "pleural_effusion_left_ml",
              "pleural_effusion_right_ml", "pleural_effusion_total_ml", "pleural_effusion_hu_mean"],
}
ALL_ORGAN_FEATURES = sum(ORGAN_FEATURES.values(), [])

ZERO_INFLATED_MIN = {"pericardial_effusion_ml": 15.6, "pericardial_effusion_largest_ml": 12.3,
                     "aortic_calcium_volume_ml": 11.7, "pericardial_effusion_n_components": 3,
                     "pleural_effusion_total_ml": 2.6, "pleural_effusion_left_ml": 2.6,
                     "pleural_effusion_right_ml": 2.6}
AICAC_POSITIVE = 10.0
AICAC_MODERATE = 100.0

HYPOTHESIS_BOUNDARY = {
    "hcm": "non-gated non-contrast CT cannot measure septal asymmetry; imaging cannot separate HCM from hypertensive "
           "remodeling, echocardiography and blood-pressure history decide",
    "hypertension": "imaging shows remodeling only (LV mass, wall thickness, aortic diameter); hypertension itself is "
                    "a clinical diagnosis, blood-pressure history decides",
}
NOT_MEASURABLE = {
    "septal_freewall_ratio_p95": "non-gated 1.5 mm CT cannot measure septal asymmetry",
    "mean_wall_thickness_mm": "proxy not used; wall_thickness_p50_mm is reported instead",
}
KNOWN_UNRELIABLE = {"pericardial_effusion_surface_coverage": "1-voxel contact rule; an epicardial fat gap forces 0 "
                                                             "in a fraction of true effusions"}


def unit_of(f):
    if f.endswith("_ml") or "MeshVolume" in f or "VoxelVolume" in f:
        return "mL" if f.endswith("_ml") else "mm³"
    if f.endswith("_mm"):
        return "mm"
    if f.endswith("_mm2") or "SurfaceArea" in f:
        return "mm²"
    if "_hu_" in f or f.endswith("_hu"):
        return "HU"
    if f.endswith("_g"):
        return "g"
    if "Diameter" in f or "AxisLength" in f:
        return "mm"
    return ""


LABEL_ORGANS = {"cardiomegaly": ["heart"], "pericardial_effusion": ["pericardial_effusion", "heart"],
                "cad": ["heart", "aorta"], "hypertension": ["heart", "aorta"], "hcm": ["myocardium", "heart"],
                "dcm": ["chambers", "heart"], "myocarditis": ["myocardium", "heart"],
                "pericarditis": ["pericardial_effusion", "heart"], "healthy": ["heart"]}
PAIRS = [("hcm", "hypertension"), ("dcm", "cardiomegaly"), ("pericarditis", "pericardial_effusion"),
         ("myocarditis", "pericarditis"), ("cad", "hypertension")]

ESCALATE = {"pericarditis": "echocardiography ± CMR", "myocarditis": "CMR (T1/T2/LGE) + troponin",
            "hcm": "echocardiography + BP history", "dcm": "echocardiography", "cad": "CCTA / calcium scoring",
            "hypertension": "BP history + echocardiography", "pericardial_effusion": "echocardiography",
            "cardiomegaly": "echocardiography", "healthy": "clinical follow-up"}

P_FLOOR = 0.05
HEALTHY_CUT = 0.95
RISK_LOW_SENS = 95.0
RISK_HIGH_SPEC = {"healthy": 95.0, "cardiomegaly": 95.0, "pericardial_effusion": 95.0, "cad": 95.0,
                  "hypertension": 97.5, "hcm": 97.5, "dcm": 97.5, "myocarditis": 97.5, "pericarditis": 97.5}

REMEASURE_MAP = {"myocardium_hu_mean": ("myocardial", "myocardium_hu_mean_strict"),
                 "myocardium_hu_std": ("myocardial", "myocardium_hu_std_strict"),
                 "myocardium_hu_p10": ("myocardial", "myocardium_hu_p10_strict"),
                 "myocardium_hu_iqr": ("myocardial", "myocardium_hu_iqr_strict"),
                 "ctr_approx": ("chamber", "ctr_midventricular"),
                 "pericardial_effusion_surface_coverage": ("pericardial", "coverage_fixed")}
LEDGER_CONFLICT_MIN = 0.5

GAMMA = 0.5
MAX_BUDGET = 5
SEG_THRESHOLD = 128
