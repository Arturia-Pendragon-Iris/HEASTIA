from .config import LABEL_ORGANS, LABELS, PAIRS


def build_ledger(rec):
    r0 = next(x for x in rec["rounds"] if x["round"] == 0)
    hl = next((x for x in rec["rounds"] if x["actor"] == "hypothesis_layer"), {})
    readouts, contrib = hl.get("readouts", {}), hl.get("readout_contributions", {})
    organ_entries = [x for x in rec["rounds"] if x["round"] == 1 and x["actor"].startswith("agent:")]
    findings = {f["measure"]: dict(f, organ=e["actor"].replace("agent:", "")) for e in organ_entries for f in e["findings"]}
    d = rec["decision"]
    post = {h["label"]: h for h in d.get("hypotheses", [])}
    labels = list(r0.get("hypotheses", [])) + [c["label"] for c in rec["conflicts"]]
    if d.get("top"):
        labels.append(d["top"])
    labels = sorted({l for l in labels if l in LABELS}, key=lambda l: -(post.get(l, {}).get("posterior") or 0))
    ledger = {}
    for lab in labels:
        st, ro, cb = r0["status"][lab], readouts.get(lab, {}), contrib.get(lab, {})
        support, against, uncertain = [], [], []
        for m, f in findings.items():
            item = dict(kind="finding", id=f["id"], organ=f["organ"], measure=m, value=f.get("value"), unit=f.get("unit"),
                        percentile=f.get("percentile"), ref=f.get("ref"), status=f["status"],
                        note=f.get("reliability_note") or f.get("reason"))
            if f["status"] != "measured" and (m in ro.get("features", []) or f["organ"] in LABEL_ORGANS.get(lab, [])):
                uncertain.append(item)
                continue
            dirn = (f.get("direction") or {}).get(lab)
            if dirn == "support":
                support.append(item)
            elif dirn == "refute":
                against.append(item)
        for feat, cval in sorted(cb.items(), key=lambda kv: -abs(kv[1])):
            f = findings.get(feat, {})
            item = dict(kind="readout_term", measure=feat, contribution=cval, value=f.get("value"), unit=f.get("unit"),
                        percentile=f.get("percentile"), organ=f.get("organ"), imputed=feat in (ro.get("imputed") or []))
            if item["imputed"]:
                uncertain.append(dict(item, status="imputed", note="missing, imputed with the reference median"))
                continue
            (support if cval > 0 else against).append(item)
        fm_item = dict(kind="fm", p=r0["p"][lab], rank=st["p_rank"], pos=st["pos"], u1=r0["u1"][lab],
                       attention=(r0.get("attention_by_label") or {}).get(lab, {}))
        (support if st["pos"] else against).append(fm_item)
        h = post.get(lab, {})
        ledger[lab] = dict(label=lab, fm=fm_item, readout=dict(ro, contributions=cb), support=support, against=against,
                           uncertain=uncertain, conflicts=[c for c in rec["conflicts"] if c["label"] == lab],
                           fusion=dict(ledger=h.get("ledger"), posterior=h.get("posterior"), status=h.get("status")),
                           pair=[p for p in PAIRS if lab in p], organs=LABEL_ORGANS.get(lab, []))
    log = dict(qc=rec["inputs"]["ct"].get("image_qc"), image_quality=rec["inputs"]["ct"].get("image_quality"),
               seg_quality=rec["inputs"]["ct"].get("seg_quality"), round0=r0,
               organs=[dict(actor=e["actor"], reliability=e.get("reliability"), stance=e.get("stance"),
                            findings=e["findings"]) for e in organ_entries],
               readouts=readouts, conflicts=rec["conflicts"], round2=[x for x in rec["rounds"] if x["round"] == 2],
               decision=d)
    return dict(case_id=rec["case_id"], hypotheses=labels, ledger=ledger, log=log)
