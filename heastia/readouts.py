import json
import os

import numpy as np
import xgboost as xgb

from .config import AICAC_MODERATE, AICAC_POSITIVE, COMPOSITE_OF, LABELS, READOUT_LABEL, READOUT_VERDICT


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Readouts:
    def __init__(self, reference, readout_dir):
        self.r = reference["readouts"]
        self.qgrid = reference["qgrid"]
        self.aicac_ref = reference.get("aicac_ref")
        self.xgb, self.params = {}, {}
        with open(os.path.join(readout_dir, "params.json")) as fh:
            params = json.load(fh)
        for lab, pr in params.items():
            m = xgb.XGBClassifier()
            m.load_model(os.path.join(readout_dir, f"xgb_{lab}.json"))
            neg = np.sort(np.asarray(pr["neg_scores"], dtype=float))
            self.xgb[lab] = m
            self.params[lab] = dict(feats=list(pr["feats"]), neg=neg, thr=float(np.quantile(neg, 0.90)))

    def xgb_score(self, lab, feats):
        pr = self.params[lab]
        key = COMPOSITE_OF.get(lab)
        med = self.r[key]["medians"] if key in self.r else {}
        x, imputed = [], []
        for f in pr["feats"]:
            v = feats.get(f)
            if v is None or not np.isfinite(v):
                v = med.get(f, np.nan)
                imputed.append(f)
            x.append(v)
        x = np.array([x], float)
        model = self.xgb[lab]
        s = float(model.predict_proba(x)[0, 1])
        contrib = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0]
        phi = {f: float(v) for f, v in zip(pr["feats"], contrib[:-1])}
        pct = float(np.searchsorted(pr["neg"], s) / len(pr["neg"]))
        return dict(xgb_score=s, xgb_thr=pr["thr"], xgb_call=("support" if s > pr["thr"] else "refute"),
                    xgb_percentile_vs_negative=pct, xgb_n_missing=len(imputed), xgb_imputed=imputed,
                    xgb_n_feats=len(pr["feats"]), xgb_feats=list(pr["feats"]), xgb_phi=phi,
                    xgb_bias=float(contrib[-1]))

    def composite(self, key, feats):
        r = self.r[key]
        x, imputed = [], []
        for f in r["feats"]:
            v = feats.get(f)
            if v is None or not np.isfinite(v):
                v = r["medians"][f]
                imputed.append(f)
            x.append(v)
        z = (np.array(x) - r["mean"]) / r["scale"]
        s = float(_sigmoid(float(np.dot(z, r["coef"]) + r["intercept"])))
        return dict(score=s, percentile_vs_negative=float(np.interp(s, r["neg_scores"], self.qgrid)),
                    percentile_vs_all=float(np.interp(s, r["all_scores"], self.qgrid)), threshold=r["thr_spe90"],
                    call=("support" if s > r["thr_spe90"] else "refute"), imputed=imputed, n_imputed=len(imputed),
                    features=list(r["feats"]), contributions={f: float(c * zz) for f, c, zz in zip(r["feats"], r["coef"], z)},
                    own_auc=r["own_auc"], verdict=READOUT_VERDICT.get(key, "unknown"), readout=key)

    def run(self, feats, use_aicac=True, aicac_unreliable=False):
        out = {READOUT_LABEL[key]: self.composite(key, feats) for key in self.r}
        ag = feats.get("agatston")
        if use_aicac and self.aicac_ref is not None:
            if ag is not None and np.isfinite(ag) and not aicac_unreliable:
                pct = float(np.interp(ag, self.aicac_ref["q"], self.qgrid))
                out["cad_composite"] = out["cad"]
                out["cad"] = dict(score=pct, percentile_vs_negative=pct, percentile_vs_all=pct, threshold=AICAC_POSITIVE,
                                  call=("support" if ag > AICAC_POSITIVE else "refute"),
                                  severity=("moderate_or_more" if ag >= AICAC_MODERATE
                                            else "mild" if ag > AICAC_POSITIVE else "none"),
                                  imputed=[], n_imputed=0, features=["agatston"], contributions={"agatston": float(ag)},
                                  own_auc=None, verdict=READOUT_VERDICT["cad_aicac"], readout="ai_cac", agatston=float(ag))
            else:
                out["cad"]["note"] = "AI-CAC unavailable or unreliable; composite used"
        for lab in list(out):
            if lab in self.xgb:
                out[lab].update(self.xgb_score(lab, feats))
        return out


def evidence_conflicts(status, readouts, cut=0.95, min_gap=0.3):
    out = []
    for lab, ro in readouts.items():
        if lab not in status or lab not in LABELS:
            continue
        fm_pos = status[lab]["pos"]
        ro_rank = ro["percentile_vs_negative"]
        ro_pos = ro_rank >= cut
        ro["call"] = "support" if ro_pos else "refute"
        if fm_pos != ro_pos and abs(status[lab]["p_rank"] - ro_rank) >= min_gap:
            sev = (1 - ro["percentile_vs_all"]) if fm_pos else ro["percentile_vs_all"]
            if lab == "healthy":
                sev = 1 - sev
            out.append(dict(label=lab, fm_pos=fm_pos, readout_pos=ro_pos, severity=float(sev), readout=ro["readout"],
                            verdict=ro["verdict"], actionable=(ro["verdict"] == "ideal")))
    return out
