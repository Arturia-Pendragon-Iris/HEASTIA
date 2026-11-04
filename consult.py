import argparse
import json
import os
import pickle
import time
import traceback

import numpy as np
import pandas as pd
import yaml

from heastia.attention import attention_conflicts, pool_masks
from heastia.config import (AICAC_MODERATE, AICAC_POSITIVE, ALL_ORGAN_FEATURES, DISEASES, HYPOTHESIS_BOUNDARY,
                            KNOWN_UNRELIABLE, LABELS, MAX_BUDGET, NOT_MEASURABLE)
from heastia.fm import FMEngine, fm_status, risk_tier
from heastia.fusion import fragility, readout_votes
from heastia.host import run_host
from heastia.image_quality import image_quality, slice_thickness, unreliable_features
from heastia.io import finite, load_npz, load_optional, read_table, to_jsonable
from heastia.organs import OrganAgents
from heastia.qc import qc_gate
from heastia.readouts import Readouts, evidence_conflicts
from heastia.remeasure import Toolkit
from heastia.segqc import failed_features, seg_quality


def get(r, k, default=None):
    v = getattr(r, k, default)
    return default if v is None or (isinstance(v, float) and v != v) else v


def parse_sex(s):
    s = str(s or "").strip().upper()
    return "M" if s.startswith("M") else "F" if s.startswith("F") else "ALL"


def abstain(rec, reasons, text):
    rec["decision"] = dict(triage="abstain", abstain=True, escalate=None, hypotheses=[], fragility=[],
                           not_assessed=reasons, reason=text)
    rec["report"] = dict(text=text)
    return rec


def consult_case(r, ctx, args):
    fm, organs, readouts, toolkit, llm = ctx["fm"], ctx["organs"], ctx["readouts"], ctx["toolkit"], ctx["llm"]
    cid = str(r.case_id)
    rec = dict(case_id=cid, patient_id=str(get(r, "patient_id", cid)), regime=args.regime,
               run=dict(**fm.info, host=args.host, max_budget=args.budget, llm=(llm.model_id if llm else None)),
               inputs=dict(ct=dict(series=str(get(r, "series", "")), slice_thickness_mm=get(r, "slice_thickness_mm"))),
               rounds=[], conflicts=[], decision={}, report=None)
    vol = get(r, "volume")
    if not isinstance(vol, str) or not os.path.exists(vol):
        rec["inputs"]["ct"]["image_qc"] = dict(passed=False, hard_failures=["no_usable_chest_series"], flags=[],
                                               volumes_ml={}, score=0.0)
        return abstain(rec, ["no_usable_chest_series"], "No usable chest series; consultation not performed."), None
    arr, meta = load_npz(vol)
    card, eff = load_optional(get(r, "cardiac")), load_optional(get(r, "effusion"))
    age = get(r, "age_years")
    qc = qc_gate(meta, get(r, "series", ""), get(r, "body_part", ""), arr, card,
                 fov_extended=bool(get(r, "fov_extended", False)), age_years=float(age) if age is not None else None)
    rec["inputs"]["ct"]["image_qc"] = qc
    if not qc["passed"]:
        return abstain(rec, qc["hard_failures"], "QC gate failed before Round 0: " + "; ".join(qc["hard_failures"])), None
    thick = slice_thickness(meta, get(r, "slice_thickness_mm"))
    rec["inputs"]["ct"]["slice_thickness_mm"] = thick
    iq = image_quality(arr, card, get(r, "series", ""), meta, thick)
    sq = seg_quality(arr, card, eff)
    rec["inputs"]["ct"].update(image_quality=iq, seg_quality=sq)

    fold = get(r, "fold") if args.oof else None
    fmo = fm.predict(arr, bias=ctx["bias"].get(cid), fold=fold)
    st = fm_status(fmo["p"], ctx["fm_ref"])
    ranked = sorted(DISEASES, key=lambda l: -st[l]["p_rank"])
    hyps = [l for l in ranked if st[l]["pos"]]
    if args.regime == "differential":
        for l in sorted(DISEASES, key=lambda l: -st[l]["p"])[:2]:
            if l not in hyps:
                hyps.append(l)
    att_conf, occ = attention_conflicts(st, fmo["attention"], pool_masks(card, eff, fm.pgrid))
    rec["rounds"].append(dict(round=0, actor="FM", p=fmo["p"], fold_std=fmo["fold_std"],
                              status={k: dict(pos=v["pos"], thr=v["thr"], p_rank=v["p_rank"]) for k, v in st.items()},
                              u1={k: v["u1"] for k, v in st.items()}, hypotheses=hyps,
                              attention=occ.get(hyps[0], {}) if hyps else {}, attention_by_label=occ))

    row = ctx["features"].loc[cid].to_dict() if cid in ctx["features"].index else {}
    fv = {k: (float(v) if finite(v) else None) for k, v in row.items() if finite(v) or v is None or v != v}
    if ctx["calcium"] is not None and cid in ctx["calcium"].index and finite(ctx["calcium"].loc[cid, "agatston"]):
        fv["agatston"] = float(ctx["calcium"].loc[cid, "agatston"])
    bad = failed_features(sq, list(fv))
    unrel = unreliable_features(iq["flags"] + qc["flags"], list(fv))
    for f in bad:
        fv[f] = None
    reliability = dict(seg_qc=("pass" if sq["score"] >= 0.7 else "degraded"), seg_qc_score=sq["score"],
                       seg_failed=sq["failed_structures"], image_quality_score=iq["score"], image_flags=iq["flags"],
                       imputed_features=[k for k, v in fv.items() if v is None and k in ALL_ORGAN_FEATURES],
                       unreliable_features=sorted(unrel),
                       in_distribution=not any(f.startswith("pediatric") for f in qc["flags"]), image_qc_flags=qc["flags"])
    organ_entries = organs.run(fv, parse_sex(get(r, "sex")), reliability)
    for e in organ_entries:
        for f in e["findings"]:
            if f["measure"] in bad:
                f["status"] = "qc_failed"
                f["reason"] = "depends on failed segmentation: " + ",".join(bad[f["measure"]])
            if f["measure"] in unrel:
                f["reliability_note"] = "unreliable under " + ",".join(unrel[f["measure"]])
    findings = {f["measure"]: f for e in organ_entries for f in e["findings"]}
    if "agatston" in fv:
        ag = fv["agatston"]
        call = "support" if ag > AICAC_POSITIVE else "refute"
        organ_entries.append(dict(round=1, actor="agent:aorta_coronary:ai_cac", reliability=dict(model="AI-CAC"),
                                  findings=[dict(id="F-CAC-00", measure="agatston", value=ag, unit="AU", status="measured",
                                                 direction={"cad": call},
                                                 severity=("moderate_or_more" if ag >= AICAC_MODERATE
                                                           else "mild" if ag > AICAC_POSITIVE else "none"))],
                                  stance={"cad": call}))
    rec["rounds"] += organ_entries
    ro = readouts.run(fv, aicac_unreliable=any(f.startswith("contrast") for f in qc["flags"]))
    ev_conf = evidence_conflicts(st, ro)
    rec["rounds"].append(dict(round=1, actor="hypothesis_layer",
                              readouts={k: {kk: vv for kk, vv in v.items() if kk != "contributions"}
                                        for k, v in ro.items() if k in LABELS},
                              readout_contributions={k: v["contributions"] for k, v in ro.items()}))
    ro = {k: v for k, v in ro.items() if k in LABELS}

    tiers = {l: risk_tier(ctx["tiers"], l, fmo["p"][l]) for l in LABELS}
    case = dict(arr=arr, cardiac=card, effusion=eff, feats=fv, case_id=cid)
    round2, conflicts, hyp_status, dec, gate = run_host(llm if args.host == "llm" else None, st, ro, ev_conf, att_conf,
                                                        case, findings, tiers, readouts, toolkit, max_budget=args.budget)
    rec["conflicts"], rec["host"] = conflicts, gate
    rec["rounds"] += round2
    dec["fragility"] = fragility(st, readouts, fv, hyp_status, conflicts, dec)
    dec["readout_validity"] = {l: dict(votes=readout_votes(v), verified=bool(v.get("readout_verified")),
                                       not_reproducible=bool(v.get("not_reproducible")),
                                       not_reproducible_features=v.get("not_reproducible_features"))
                               for l, v in ro.items() if "xgb_score" in v}
    dec["not_assessed"] = ([f"{f}: {why}" for f, why in NOT_MEASURABLE.items()]
                           + [f"{f} (unreliable): {why}" for f, why in KNOWN_UNRELIABLE.items()]
                           + [f"{f}: depends on failed segmentation ({','.join(v)})" for f, v in list(bad.items())[:8]]
                           + [f"{l}: {HYPOTHESIS_BOUNDARY[l]}" for l in HYPOTHESIS_BOUNDARY if l in hyps]
                           + ["clinical history and chief complaint: not used (image-only consultation)"]
                           + [f"contrast-enhanced acquisition ({f}): HU-based findings and AI-CAC unreliable"
                              for f in qc["flags"] if f.startswith("contrast_enhanced")])
    rec["decision"] = dec
    extra = dict(arr=arr, cardiac=card, effusion=eff, attention=fmo["attention"], tiers=tiers, ranked=ranked, hyps=hyps,
                 st=st, iq=iq, sq=sq, round2=round2)
    return rec, extra


def summary_row(r, rec, extra, sec):
    row = dict(case_id=rec["case_id"], patient_id=rec["patient_id"])
    d = rec["decision"]
    if extra is None:
        return dict(row, qc_passed=False, triage=d.get("triage"), top=None, sec=sec)
    post = {h["label"]: h["posterior"] for h in d["hypotheses"]}
    status = {h["label"]: h["status"] for h in d["hypotheses"]}
    conflicts = rec["conflicts"]
    return dict(row, qc_passed=True, triage=d["triage"], top=d["top"], fm_top=extra["ranked"][0] if extra["ranked"] else None,
                n_hyp=len(extra["hyps"]), n_conflicts=len(conflicts),
                n_evidence_conf=sum(1 for c in conflicts if c["type"] == "evidence"),
                n_attention_conf=sum(1 for c in conflicts if c["type"] == "attention"),
                n_round2=len(extra["round2"]), host_stop=rec["host"]["stop"], n_fragile=len(d["fragility"]),
                image_quality=extra["iq"]["score"], seg_quality=extra["sq"]["score"],
                **{f"p_{l}": extra["st"][l]["p"] for l in LABELS}, **{f"post_{l}": post.get(l) for l in LABELS},
                **{f"status_{l}": status.get(l) for l in LABELS},
                **{f"tier_{h['label']}": h["reliability"]["tier"] for h in d["hypotheses"]}, sec=sec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--worklist", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--calcium", default=None)
    ap.add_argument("--per-vessel", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="llm", choices=["llm", "rules"])
    ap.add_argument("--regime", default="differential", choices=["differential", "screening"])
    ap.add_argument("--budget", type=int, default=MAX_BUDGET)
    ap.add_argument("--oof", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--narrator", default="llm", choices=["llm", "template"])
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    ref_dir = cfg["reference_dir"]
    with open(os.path.join(ref_dir, "reference.pkl"), "rb") as fh:
        reference = pickle.load(fh)
    with open(os.path.join(ref_dir, "fm_reference.pkl"), "rb") as fh:
        fm_ref = pickle.load(fh)["ref"]
    tiers_path = os.path.join(ref_dir, "risk_tiers.json")
    tiers = json.load(open(tiers_path)) if os.path.exists(tiers_path) else {}

    wl = read_table(args.worklist)
    if args.cases:
        wl = wl[wl.case_id.astype(str).isin(args.cases)]
    if args.limit:
        wl = wl.head(args.limit)
    feats = read_table(args.features)
    feats["case_id"] = feats.case_id.astype(str)
    feats = feats[feats.case_id.isin(wl.case_id.astype(str))].drop_duplicates("case_id").set_index("case_id")
    calcium = None
    if args.calcium:
        calcium = read_table(args.calcium)
        calcium["case_id"] = calcium.case_id.astype(str)
        calcium = calcium.drop_duplicates("case_id").set_index("case_id")

    fm = FMEngine(cfg["encoder_ckpt"], cfg["heads"], pool=cfg.get("pool", 2))
    bias = {}
    if cfg.get("heart_bias"):
        from heastia.pretraining.features import load_bias
        ids = wl.case_id.astype(str).tolist()
        b, _ = load_bias(cfg["heart_bias"], ids, fm.ntok)
        bias = {c: b[i] for i, c in enumerate(ids) if np.any(b[i])}
    llm = None
    if args.host == "llm" or (args.report and args.narrator == "llm"):
        from heastia.llm import LLM
        llm = LLM(**cfg["llm"])
    ctx = dict(fm=fm, fm_ref=fm_ref, tiers=tiers, organs=OrganAgents(reference),
               readouts=Readouts(reference, os.path.join(ref_dir, "readouts")),
               toolkit=Toolkit.from_files(os.path.join(ref_dir, "remeasure_tolerance.json"), args.per_vessel),
               llm=llm, features=feats, calcium=calcium, bias=bias)

    rec_dir, html_dir = os.path.join(args.out, "records"), os.path.join(args.out, "reports")
    os.makedirs(rec_dir, exist_ok=True)
    if args.report:
        os.makedirs(html_dir, exist_ok=True)
    summary_csv = os.path.join(args.out, "summary.csv")
    rows, done = [], set()
    if args.resume:
        for p in os.listdir(rec_dir):
            try:
                if "error" not in json.load(open(os.path.join(rec_dir, p))):
                    done.add(p[:-5])
            except Exception:
                pass
        if os.path.exists(summary_csv):
            prev = pd.read_csv(summary_csv, dtype={"case_id": str})
            rows = prev[prev.case_id.isin(done)].to_dict("records")

    for i, r in enumerate(wl.itertuples(), 1):
        cid = str(r.case_id)
        if cid in done:
            continue
        t0 = time.time()
        try:
            rec, extra = consult_case(r, ctx, args)
            if args.report and extra is not None:
                from heastia.narrator import narrate, narrate_template
                from heastia.report import build_html
                nar = narrate(llm, rec) if args.narrator == "llm" else narrate_template(rec)
                rec["report"] = dict(text=nar["final"]["text"], fact_check=nar["final"].get("passed"))
                with open(os.path.join(html_dir, f"{cid}_narrative.json"), "w") as fh:
                    json.dump(nar, fh, ensure_ascii=False, indent=1)
                build_html(to_jsonable(rec), extra["arr"], extra["cardiac"], extra["effusion"], extra["attention"], nar,
                           ctx["tiers"], os.path.join(html_dir, f"{cid}.html"), meta_row=r._asdict())
            rows.append(summary_row(r, rec, extra, time.time() - t0))
        except Exception as e:
            traceback.print_exc()
            rec = dict(case_id=cid, error=repr(e)[:500])
            rows.append(dict(case_id=cid, triage="error", error=repr(e)[:200], sec=time.time() - t0))
        with open(os.path.join(rec_dir, f"{cid}.json"), "w") as fh:
            json.dump(to_jsonable(rec), fh, ensure_ascii=False, indent=1)
        print(f"[{i}/{len(wl)}] {cid} -> {rows[-1].get('triage')} top={rows[-1].get('top')} {rows[-1]['sec']:.1f}s",
              flush=True)
        if i % 25 == 0:
            pd.DataFrame(rows).to_csv(summary_csv, index=False)
    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    print(f"wrote {summary_csv}")


if __name__ == "__main__":
    main()
