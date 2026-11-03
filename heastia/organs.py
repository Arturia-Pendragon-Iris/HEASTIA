import numpy as np

from .config import (DIRECTION_OVERRIDE, INVERTED_COMPOSITES, KNOWN_UNRELIABLE, NOT_MEASURABLE, ORGAN_FEATURES,
                     READOUT_LABEL, ZERO_INFLATED_MIN, unit_of)


def _pct(v, q):
    return float(np.interp(v, q, np.linspace(0, 1, len(q))))


class OrganAgents:
    def __init__(self, reference):
        self.ref = reference["feature_ref"]
        self.qgrid = reference["qgrid"]
        self.dir = {}
        for key, r in reference["readouts"].items():
            lab = READOUT_LABEL[key]
            for f, s in r["direction"].items():
                if key in INVERTED_COMPOSITES:
                    s = -s
                self.dir.setdefault(f, {})[lab] = DIRECTION_OVERRIDE.get((f, lab), s)

    def _ref_for(self, f, sex):
        d = self.ref.get(f, {})
        if sex in d:
            return d[sex], sex
        if "ALL" in d:
            return d["ALL"], "ALL"
        return None, None

    def finding(self, fid, f, value, sex, imputed):
        if f in NOT_MEASURABLE:
            return dict(id=fid, measure=f, value=None, unit=unit_of(f), status="not_measurable",
                        reason=NOT_MEASURABLE[f], direction={})
        if value is None or not np.isfinite(value):
            return dict(id=fid, measure=f, value=None, unit=unit_of(f), status="qc_failed",
                        reason="missing after extraction", direction={})
        r, used_sex = self._ref_for(f, sex)
        out = dict(id=fid, measure=f, value=float(value), unit=unit_of(f), status="measured", reason=None, ref=None,
                   percentile=None, direction={})
        if r is not None:
            q = r["q"]
            pct = _pct(value, q)
            out["ref"] = dict(sex=used_sex, p2_5=float(np.interp(0.025, self.qgrid, q)),
                              median=float(np.interp(0.5, self.qgrid, q)), p97_5=float(np.interp(0.975, self.qgrid, q)),
                              n=r["n"])
            out["percentile"] = pct
            out["abnormal"] = "high" if pct > 0.975 else ("low" if pct < 0.025 else None)
            zi = ZERO_INFLATED_MIN.get(f)
            if zi is not None:
                out["abnormal"] = "high" if value > zi else None
                out["zero_inflated_threshold"] = zi
            for lab, s in self.dir.get(f, {}).items():
                if zi is not None:
                    out["direction"][lab] = ("support" if s > 0 else "refute") if value > zi else "indeterminate"
                elif pct > 0.90:
                    out["direction"][lab] = "support" if s > 0 else "refute"
                elif pct < 0.10:
                    out["direction"][lab] = "support" if s < 0 else "refute"
                else:
                    out["direction"][lab] = "indeterminate"
        if f in KNOWN_UNRELIABLE:
            out["reliability_note"] = KNOWN_UNRELIABLE[f]
        if f in imputed:
            out["status"] = "imputed"
        return out

    def run(self, feats, sex, reliability):
        imputed = set(reliability.get("imputed_features") or [])
        entries = []
        for organ, flist in ORGAN_FEATURES.items():
            findings = [self.finding(f"F-{organ[:3].upper()}-{i:02d}", f, feats.get(f), sex, imputed)
                        for i, f in enumerate(flist)]
            votes = {}
            for fd in findings:
                for lab, d in fd.get("direction", {}).items():
                    if d != "indeterminate":
                        votes.setdefault(lab, []).append(d)
            stance = {lab: ("support" if v.count("support") > v.count("refute")
                            else "refute" if v.count("refute") > v.count("support") else "indeterminate")
                      for lab, v in votes.items()}
            entries.append(dict(round=1, actor=f"agent:{organ}", reliability=reliability, findings=findings,
                                stance=stance))
        return entries
