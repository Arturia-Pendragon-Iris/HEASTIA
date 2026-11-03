import math

from .config import AICAC_POSITIVE, COMPOSITE_OF, ESCALATE, GAMMA, LABELS
from .slices import slices


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def readout_votes(ro):
    return bool(ro and "xgb_score" in ro and 2 * ro.get("xgb_n_missing", 0) < ro.get("xgb_n_feats", 0))


def readout_term(ro):
    return logit(ro["xgb_score"]) - logit(ro["xgb_thr"])


def aicac_term(ro):
    if ro and ro.get("readout") == "ai_cac" and ro.get("agatston") is not None:
        return max(0.0, math.log1p(max(ro["agatston"], 0.0)) - math.log1p(AICAC_POSITIVE))
    return 0.0


def evidence_tier(terms, z, not_reproducible=False):
    t_fm, t_ro, t_ac = terms["fm"], terms["readout"], terms["aicac"]
    m = abs(z)
    base = "High" if m >= 3 else ("Moderate" if m >= 1 else "Low")
    conflict = t_ro != 0 and (t_fm > 0) != (t_ro > 0) and abs(t_fm) >= 0.5 and abs(t_ro) >= 0.5
    flip = any((z - t >= 0) != (z >= 0) for t in (t_fm, t_ro, t_ac))
    if not_reproducible:
        reason = "measurement_not_reproducible"
    elif t_ro == 0 and t_ac == 0:
        reason = "fm_only"
    elif conflict:
        reason = "conflict"
    elif flip:
        reason = "single_source"
    else:
        reason = "concordant"
    tier = "Moderate" if base == "High" and reason in ("conflict", "single_source", "measurement_not_reproducible") else base
    return dict(tier=tier, base_tier=base, reason=reason, abs_z=m)


def pair_outcomes(round2):
    out = {}
    for r2 in round2 or []:
        for a in r2.get("actions", []):
            res = a.get("result") or {}
            if res.get("kind") == "call_pair" and res["result"].get("resolved"):
                fav = res["result"]["favoured"]
                other = [x for x in res["pair"] if x != fav][0]
                out[fav] = +1
                out[other] = -1
    return out


def fuse(status, readouts, hyp_status, conflicts, round2, qc_passed=True):
    pairs = pair_outcomes(round2)
    hyps = []
    for lab in LABELS:
        st, ro = status[lab], readouts.get(lab)
        terms = dict(fm=logit(st["p"]), readout=0.0, aicac=0.0, pair=0.0)
        ev = []
        if readout_votes(ro):
            terms["readout"] = readout_term(ro)
            ev.append("readout:xgb_composite")
        if lab == "cad" and ro and ro.get("readout") == "ai_cac" and ro.get("agatston") is not None:
            terms["aicac"] = aicac_term(ro)
            ev.append("readout:ai_cac")
        if pairs.get(lab, 0) < 0:
            terms["pair"] = -GAMMA
            ev.append("round2:pair")
        z = sum(terms.values())
        post = sigmoid(z)
        rel = evidence_tier(terms, z, not_reproducible=bool(ro and ro.get("not_reproducible")))
        rel["readout_verified"] = bool(ro and ro.get("readout_verified"))
        rel["not_reproducible_features"] = (ro or {}).get("not_reproducible_features")
        hs = hyp_status.get(lab)
        if hs == "indeterminate":
            hstatus = "insufficient"
        elif hs == "conflict":
            hstatus = "supported_after_round2" if (pairs.get(lab, 0) > 0 and post >= 0.5) else "conflicted"
        else:
            hstatus = "supported" if post >= 0.5 else "refuted"
        h = dict(label=lab, fm_p=st["p"], fm_pos=st["pos"], u1=st["u1"], posterior=post, status=hstatus, evidence_ids=ev,
                 conflict_ids=[x["id"] for x in conflicts if x["label"] == lab], ledger=dict(terms, z=z), reliability=rel)
        if terms["readout"] and ro.get("xgb_phi"):
            sl = slices(ro)
            h["readout_slices"] = sl
            h["readout_offset"] = terms["readout"] - sum(sl.values())
        hyps.append(h)
    dis = sorted([h for h in hyps if h["label"] != "healthy"], key=lambda h: -h["posterior"])
    top = dis[0]
    if not qc_passed:
        triage, abstain = "abstain", True
    elif top["status"] == "conflicted" and 0.4 <= top["posterior"] < 0.6:
        triage, abstain = "abstain", True
    elif status["healthy"]["pos"] and all(h["posterior"] < 0.5 for h in dis):
        triage, abstain = "normal", False
    elif top["posterior"] >= 0.5:
        triage, abstain = "further_workup", False
    else:
        triage, abstain = "attention", False
    return dict(triage=triage, abstain=abstain, escalate=ESCALATE.get(top["label"]) if triage == "further_workup" else None,
                hypotheses=sorted(hyps, key=lambda h: -h["posterior"]), top=top["label"],
                n_open_conflicts=sum(1 for h in dis[:3] if h["status"] == "conflicted"),
                params=dict(gamma=GAMMA, aicac_positive=AICAC_POSITIVE))


def fragility(status, readouts_obj, feats, hyp_status, conflicts, decision):
    top = decision["top"]
    key = COMPOSITE_OF.get(top)
    if key is None:
        return []
    out = []
    for f in readouts_obj.r[key]["feats"]:
        ff = dict(feats)
        ff[f] = readouts_obj.r[key]["medians"][f]
        d = fuse(status, readouts_obj.run(ff, use_aicac=False), hyp_status, conflicts, None)
        if d["top"] != top:
            out.append(dict(drop_finding=f, flips_to=d["top"]))
    return out
