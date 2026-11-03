import json

import numpy as np
from scipy import ndimage as ndi

from .config import REMEASURE_MAP, SEG_THRESHOLD
from .slices import slice_features

VOX_ML = 1.5 / 1000.0
VESSELS = ("LM", "LAD", "LCx", "RCA")


def _m(cardiac, ch):
    return cardiac[ch] >= SEG_THRESHOLD


def _heart(cardiac):
    return _m(cardiac, 0) | _m(cardiac, 1) | _m(cardiac, 2) | _m(cardiac, 3) | _m(cardiac, 4)


def strict_myocardium_hu(arr, cardiac):
    e = ndi.binary_erosion(_m(cardiac, 0), iterations=2)
    if e.sum() < 200:
        return dict(status="not_measurable", reason=f"eroded myocardium too small ({int(e.sum())} vox)")
    hu = arr[e].astype(np.float32)
    return dict(status="measured", myocardium_hu_mean_strict=float(hu.mean()), myocardium_hu_std_strict=float(hu.std()),
                myocardium_hu_p10_strict=float(np.percentile(hu, 10)),
                myocardium_hu_iqr_strict=float(np.percentile(hu, 75) - np.percentile(hu, 25)),
                n_voxels=int(e.sum()), physiological=bool(10 <= hu.mean() <= 70))


def effusion_coverage_fixed(cardiac, effusion, iters=3):
    heart = _heart(cardiac)
    eff = effusion[1] >= SEG_THRESHOLD
    if eff.sum() * VOX_ML < 1.0:
        return dict(status="measured", pericardial_effusion_ml=float(eff.sum() * VOX_ML), coverage_fixed=0.0,
                    note="no effusion >= 1 mL")
    surf = heart & ~ndi.binary_erosion(heart, iterations=1)
    near = ndi.binary_dilation(eff, iterations=iters)
    return dict(status="measured", pericardial_effusion_ml=float(eff.sum() * VOX_ML),
                coverage_fixed=float((surf & near).sum() / max(surf.sum(), 1)), dilation_iters=iters)


def ctr_midventricular(arr, cardiac):
    heart = _heart(cardiac)
    lv = _m(cardiac, 2)
    if lv.sum() < 100:
        return dict(status="not_measurable", reason="LV mask too small")
    z = int(np.argmax(lv.sum(axis=(0, 1))))
    xs = np.where(heart[:, :, z].any(axis=0))[0]
    bx = np.where(ndi.binary_fill_holes(arr[:, :, z] > -500).any(axis=0))[0]
    if len(xs) < 5 or len(bx) < 5:
        return dict(status="not_measurable", reason="empty slice")
    return dict(status="measured", slice=z, heart_width_mm=float(xs.max() - xs.min()),
                thorax_width_mm=float(bx.max() - bx.min()),
                ctr_midventricular=float((xs.max() - xs.min()) / max(bx.max() - bx.min(), 1)))


def _as_findings(res, prefix):
    out, i = [], 0
    for d in res.values():
        if d.get("status") != "measured":
            continue
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("slice", "n_voxels", "dilation_iters"):
                i += 1
                unit = "HU" if "hu" in k else "mL" if k.endswith("_ml") else "mm" if k.endswith("_mm") else ""
                out.append(dict(id=f"{prefix}-{i:02d}", measure=k, value=float(v), unit=unit, status="measured",
                                source="round2_remeasure", direction={}))
    return out


def discriminate_pair(a, b, arr, cardiac, effusion, readouts, findings):
    ra, rb = readouts.get(a, {}), readouts.get(b, {})
    lines = []

    def f(m):
        d = findings.get(m)
        return None if d is None or d.get("percentile") is None else (d["value"], d["percentile"])

    if {a, b} == {"pericarditis", "pericardial_effusion"}:
        cov = effusion_coverage_fixed(cardiac, effusion)
        hu, fat = f("pericardial_effusion_hu_mean"), f("eat_shell_fat_fraction")
        lines.append(f"effusion {cov.get('pericardial_effusion_ml', 0):.1f} mL, fixed coverage {cov.get('coverage_fixed', 0):.2f}")
        if hu:
            lines.append(f"effusion HU mean {hu[0]:.1f} (pct {hu[1]:.2f}); higher density favours exudative effusion")
        if fat:
            lines.append(f"EAT shell fat fraction {fat[0]:.2f} (pct {fat[1]:.2f}); stranding lowers fat fraction")
        lines.append("pericardial thickening and enhancement are not measurable on non-contrast CT")
        evidence = dict(effusion=cov, effusion_hu=hu, eat_fat=fat)
    elif {a, b} == {"myocarditis", "pericarditis"}:
        s = strict_myocardium_hu(arr, cardiac)
        cov = effusion_coverage_fixed(cardiac, effusion)
        lines.append(f"strict myocardial HU mean {s.get('myocardium_hu_mean_strict', float('nan')):.1f}, "
                     f"std {s.get('myocardium_hu_std_strict', float('nan')):.1f}")
        lines.append(f"pericardial effusion {cov.get('pericardial_effusion_ml', 0):.1f} mL, "
                     f"fixed coverage {cov.get('coverage_fixed', 0):.2f}")
        lines.append("myopericarditis overlap is common; imaging alone cannot exclude either")
        evidence = dict(strict_myocardium=s, effusion=cov)
    elif {a, b} == {"hcm", "hypertension"}:
        names = ["wall_thickness_p95_mm", "myocardial_mass_g", "aorta_Maximum2DDiameterSlice", "aortic_calcium_volume_ml"]
        vals = [f(n) for n in names]
        lines.append("septal/free-wall asymmetry is not measurable on non-gated CT")
        lines += [f"{n} {v[0]:.1f} (pct {v[1]:.2f})" for n, v in zip(names, vals) if v]
        lines.append("decisive channel = hypertension history (not available to the image-only consultation)")
        evidence = dict(wall=vals[0], mass=vals[1], aorta=vals[2], calcium=vals[3])
    elif {a, b} == {"dcm", "cardiomegaly"}:
        names = ["lv_Sphericity", "lv_MeshVolume", "myocardial_lv_ratio"]
        vals = [f(n) for n in names]
        lines += [f"{n} {v[0]:.3f} (pct {v[1]:.2f})" for n, v in zip(names, vals) if v]
        lines.append("DCM = LV dilatation with sphericalisation and thin wall relative to cavity")
        evidence = dict(sphericity=vals[0], lv_volume=vals[1], myo_lv_ratio=vals[2])
    else:
        lines.append("CAD vs hypertensive remodeling: AI-CAC / aortic calcium vs mass and aortic diameter")
        evidence = dict(calcium=f("aortic_calcium_max_hu"))
    pa, pb = ra.get("percentile_vs_negative"), rb.get("percentile_vs_negative")
    return dict(lines=lines, evidence=evidence, readout_pct={a: pa, b: pb},
                favoured=a if (pa or 0) >= (pb or 0) else b, resolved=bool(abs((pa or 0) - (pb or 0)) > 0.2))


class Toolkit:
    def __init__(self, tolerance, per_vessel=None):
        self.tol = tolerance
        self.pv = per_vessel

    @classmethod
    def from_files(cls, tolerance_path, per_vessel_path=None):
        import pandas as pd
        with open(tolerance_path) as fh:
            tol = json.load(fh)["tolerance"]
        pv = pd.read_csv(per_vessel_path).set_index("case_id") if per_vessel_path else None
        return cls(tol, pv)

    def verifiable(self, ro):
        return [f for f in (ro or {}).get("xgb_feats", []) if f in REMEASURE_MAP and f in self.tol]

    def per_vessel(self, case_id):
        if self.pv is None or case_id not in self.pv.index:
            return None
        r = self.pv.loc[case_id]
        if isinstance(r.get("error"), str) and r.get("error"):
            return None
        return dict(total=int(r.agatston_total), **{v: int(r[f"{v}_agatston"]) for v in VESSELS + ("non_coronary",)},
                    n_vessels_positive=int(r.n_vessels_positive),
                    assigned_frac=None if r.assigned_frac != r.assigned_frac else float(r.assigned_frac),
                    lesions=json.loads(r.lesions))

    def verify(self, label, arr, cardiac, effusion, feats, readouts, only=None):
        ro = readouts.get(label, {})
        vf = [f for f in self.verifiable(ro) if only is None or f in only]
        need = {REMEASURE_MAP[f][1] for f in vf}
        strict = {}
        if any(m.startswith("myocardium_hu") for m in need):
            strict.update({k: v for k, v in strict_myocardium_hu(arr, cardiac).items() if k.endswith("_strict")})
        if "ctr_midventricular" in need:
            strict.update({k: v for k, v in ctr_midventricular(arr, cardiac).items() if k == "ctr_midventricular"})
        if "coverage_fixed" in need:
            strict.update({k: v for k, v in effusion_coverage_fixed(cardiac, effusion).items() if k == "coverage_fixed"})
        checks = []
        for f in vf:
            m = REMEASURE_MAP[f][1]
            orig, new = feats.get(f), strict.get(m)
            lo, hi = self.tol[f]["lo"], self.tol[f]["hi"]
            if orig is None or new is None:
                checks.append(dict(feature=f, remeasure=m, original=orig, remeasured=new, status="not_comparable"))
                continue
            d = float(new) - float(orig)
            checks.append(dict(feature=f, remeasure=m, original=float(orig), remeasured=float(new), diff=d, tol=[lo, hi],
                               reproducible=bool(lo <= d <= hi), status="compared"))
        comp = [c for c in checks if c["status"] == "compared"]
        verdict = "not_measurable" if not comp else (
            "not_reproducible" if any(not c["reproducible"] for c in comp) else "verified")
        nf = [dict(id=f"R2-VR-{label[:3].upper()}-{i + 1:02d}", measure=c["remeasure"], value=c["remeasured"],
                   unit=("HU" if "hu" in c["remeasure"] else ""), status="measured", source="round2_verify_readout",
                   direction={}, verifies=c["feature"], original=c["original"], reproducible=c.get("reproducible"))
              for i, c in enumerate(checks) if c.get("remeasured") is not None]
        return dict(kind="verify_readout", label=label, result=dict(verdict=verdict, checks=checks), new_findings=nf)

    def run(self, action, arr, cardiac, effusion, feats, readouts, findings, case_id):
        kind, _, arg = action.partition(":")
        if kind == "audit_slice":
            lab, d = arg.split("|")
            r = self.verify(lab, arr, cardiac, effusion, feats, readouts, only=set(slice_features(readouts.get(lab), d)))
            return dict(r, kind="audit_slice", consultant=d)
        if kind == "remeasure_strict_qc":
            res = dict(strict_myocardium=strict_myocardium_hu(arr, cardiac),
                       effusion_coverage=effusion_coverage_fixed(cardiac, effusion), ctr=ctr_midventricular(arr, cardiac))
            return dict(kind=kind, label=arg, result=res, new_findings=_as_findings(res, prefix="R2"))
        if kind == "call_pair":
            a, b = arg.split("|")
            return dict(kind=kind, pair=[a, b], result=discriminate_pair(a, b, arr, cardiac, effusion, readouts, findings))
        if kind == "qc_recheck_attention":
            return dict(kind=kind, label=arg, result=dict(note="attention occupancy re-read from the Round-0 log"))
        if kind == "per_vessel_calcium":
            pv = self.per_vessel(case_id)
            if pv is None:
                return dict(kind=kind, label="cad", result=dict(available=False, note="per-vessel calcium not computed"))
            nf = [dict(id=f"R2-CAC-{i + 1:02d}", measure=f"agatston_{v}", value=float(pv[v]), unit="AU", status="measured",
                       source="round2_per_vessel", direction={"cad": "support" if pv[v] > 0 else "indeterminate"})
                  for i, v in enumerate(VESSELS)]
            nf.append(dict(id="R2-CAC-05", measure="agatston_non_coronary", value=float(pv["non_coronary"]), unit="AU",
                           status="measured", source="round2_per_vessel", direction={}))
            return dict(kind=kind, label="cad", result=dict(available=True, per_vessel=pv), new_findings=nf)
        return dict(kind=kind, result=dict(note="unknown action"))
