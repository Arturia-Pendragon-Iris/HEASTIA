from .config import ORGAN_FEATURES

CONSULTANTS = ("myocardial", "chamber", "pericardial", "vascular", "thoracic")
_DOMAIN_GROUPS = (("myocardial", ("myocardium",)), ("chamber", ("chambers",)), ("pericardial", ("pericardium",)),
                  ("vascular", ("aorta_coronary", "pulmonary_vessels")), ("thoracic", ("lungs",)))
DOMAIN_OF = {f: d for d, groups in _DOMAIN_GROUPS for g in groups for f in ORGAN_FEATURES[g]}
DOMAIN_OF.update({"rv_volume_ml": "chamber", "agatston": "vascular"})
HOME = {"hcm": "myocardial", "hypertension": "myocardial", "myocarditis": "myocardial", "cardiomegaly": "chamber",
        "dcm": "chamber", "healthy": "chamber", "pericarditis": "pericardial", "pericardial_effusion": "pericardial",
        "cad": "vascular"}


def domain(f):
    return DOMAIN_OF.get(f, "other")


def slices(ro):
    phi = (ro or {}).get("xgb_phi")
    if not phi:
        return {}
    out = {}
    for f, v in phi.items():
        out[domain(f)] = out.get(domain(f), 0.0) + v
    return out


def slice_features(ro, d):
    return [f for f in (ro or {}).get("xgb_feats", []) if domain(f) == d]


def users_of(feature, readouts):
    return sorted(l for l, r in readouts.items() if feature in (r or {}).get("xgb_feats", []))
