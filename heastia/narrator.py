import json
import re
from concurrent.futures import ThreadPoolExecutor

from . import names as N

SYS = ("You are the scribe of a cardiac imaging consultation. From the given structured data only, write one concise "
       "clinical paragraph in English (≤ 150 words), in the register of a senior radiologist. Rules: no numbers or "
       "conclusions absent from the data; no causal inference; use the given measurement names; cite evidence IDs in "
       "square brackets; phrase as \"imaging phenotype supports / does not support\"; state conflicts explicitly. Output "
       "the paragraph only. Cite only evidence IDs copied verbatim from the data; never invent an ID and never use "
       "numbered reference markers such as [1]; if the data contain no ID for a statement, cite nothing.")
SYS_FINAL = ("You write the physician-facing report of a cardiac imaging consultation. From the structured summary, write "
             "five sections in English: (1) Conclusion (≤5 lines: the FIRST sentence must answer whether cardiac disease "
             "is present, using the \"overall\" field verbatim; then triage, hypotheses ranked by support with status, "
             "recommended next step, abstention if any) (2) Key evidence (by organ, each with value and evidence ID, ≤10 "
             "items) (3) Consultation minutes (≤8 lines) (4) Fragility of the conclusion (5) Not assessed. Rules: cite only "
             "IDs and numbers present in the summary; no new judgements or causal inference; this is an impression, not a "
             "diagnosis, and the physician decides; conflicts are shown as they are. Cite only evidence IDs copied verbatim "
             "from the data; never invent an ID and never use numbered reference markers such as [1]; if the data contain "
             "no ID for a statement, cite nothing.")
PROMPTS = dict(qc="QC gate (before Round 0):", round0="Round 0 · Foundation-model triage:",
               round1="Round 1 · Organ-agent evidence and hypothesis readouts:", conflicts="Conflict audit:",
               round2="Round 2 · Targeted evidence:", round3="Round 3 · Deterministic fusion:")
TITLES = dict(qc="QC gate", round0="Round 0 · Foundation-model triage", round1="Round 1 · Organ-agent evidence",
              conflicts="Conflict audit", round2="Round 2 · Targeted evidence", round3="Round 3 · Fusion and triage",
              final="Consultation conclusion")
_INDEX_REF = re.compile(r"\s*\[\d+(?:\s*[-–,]\s*\d+)*\]")


def lab(l):
    return N.T(N.LABEL, l)


def fact_check(text, rec):
    ids = set()
    for x in rec["rounds"]:
        for f in x.get("findings", []):
            ids.add(f["id"])
        for a in x.get("actions", []):
            ids.add(a.get("id"))
            for nf in (a.get("result") or {}).get("new_findings", []) or []:
                ids.add(nf["id"])
    ids |= {c["id"] for c in rec["conflicts"]}
    cited = set(re.findall(r"\[([A-Z0-9\-]+)\]", text))
    bad_ids = sorted(i for i in cited if i not in ids)
    nums = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            nums.add(float(o))

    walk(rec)
    text_nums = [float(n) for n in re.findall(r"(?<![\w.\-])\d+\.\d+(?![\d])|(?<![\w.\-])\d{2,}(?![\d.])", text)]

    def ok(v):
        for n in nums:
            if abs(v - n) <= max(0.011, 0.006 * abs(n)) or abs(v - round(n, 1)) < 0.06 or abs(v - round(n, 2)) < 0.006:
                return True
            if 0 <= n <= 1 and abs(v - n * 100) < 0.6:
                return True
        return False

    unsupported = sorted({v for v in text_nums if not ok(v)})
    return dict(n_cited=len(cited), bad_ids=bad_ids, n_numbers=len(text_nums), unsupported_numbers=unsupported[:20],
                passed=(not bad_ids and len(unsupported) <= max(1, len(text_nums) // 10)))


def correction_note(fc):
    return ("\n\nThe previous output failed the programmatic fact-check: "
            + (f"cited IDs not in the record: {', '.join(fc['bad_ids'])}; " if fc["bad_ids"] else "")
            + (f"numbers not found in the record: {', '.join(str(v) for v in fc['unsupported_numbers'])}; "
               if fc["unsupported_numbers"] else "")
            + "Rewrite using only IDs and numbers that appear in the record.")


def sections(rec):
    r0 = next(x for x in rec["rounds"] if x["round"] == 0)
    ct = rec["inputs"]["ct"]
    qc, iq, sq = ct.get("image_qc", {}), ct.get("image_quality", {}), ct.get("seg_quality", {})
    S = dict(qc=dict(passed=qc.get("passed"), flags=qc.get("flags"),
                     volumes_ml={k: round(v) for k, v in (qc.get("volumes_ml") or {}).items()},
                     image_quality=dict(score=iq.get("score"), flags=iq.get("flags"),
                                        noise_hu=(iq.get("metrics") or {}).get("noise_hu"),
                                        kernel=(iq.get("metrics") or {}).get("kernel")),
                     seg_quality=dict(score=sq.get("score"), failed=sq.get("failed_structures"))))
    S["round0"] = dict(probabilities={lab(k): round(v, 3) for k, v in r0["p"].items()},
                       calls={lab(k): ("positive" if v["pos"] else "negative") for k, v in r0["status"].items()},
                       hypotheses=[lab(h) for h in r0["hypotheses"]],
                       attention_on_organs_for_top_hypothesis={k: round(v, 2) for k, v in (r0.get("attention") or {}).items()
                                                               if k in ("heart", "myocardium", "chambers",
                                                                        "pericardial_effusion", "lungs")})
    organs = []
    for x in rec["rounds"]:
        if x["round"] != 1 or not x["actor"].startswith("agent:"):
            continue
        ab = []
        for f in x["findings"]:
            if f.get("abnormal"):
                v, u = N.unit_display(f.get("value"), f.get("unit"))
                ref = f.get("ref") or {}
                lo, hi = N.unit_display(ref.get("p2_5"), f.get("unit")), N.unit_display(ref.get("p97_5"), f.get("unit"))
                ab.append(dict(id=f["id"], name=N.feature_name(f["measure"]), value=(round(v, 2) if v is not None else None),
                               unit=u, reference=f"{lo[0]:.2f}–{hi[0]:.2f}" if lo[0] is not None else None,
                               percentile=round(f["percentile"], 3), abnormal=f["abnormal"],
                               direction={lab(k): d for k, d in (f.get("direction") or {}).items() if d != "indeterminate"},
                               note=f.get("reliability_note")))
            elif f["status"] != "measured":
                ab.append(dict(id=f["id"], name=N.feature_name(f["measure"]), status=f["status"], reason=f.get("reason")))
        organs.append(dict(agent=N.T(N.ORGAN, x["actor"].replace("agent:", "")),
                           stance={lab(k): v for k, v in (x.get("stance") or {}).items() if v != "indeterminate"},
                           abnormal_or_unmeasurable=ab[:12]))
    hl = next((x for x in rec["rounds"] if x["actor"] == "hypothesis_layer"), {})
    S["round1"] = dict(organ_agents=organs, hypothesis_readouts={
        lab(k): dict(score=round(v["score"], 3), percentile_vs_negative=round(v["percentile_vs_negative"], 3), call=v["call"])
        for k, v in hl.get("readouts", {}).items()})
    S["conflicts"] = [dict(id=c["id"], type=N.T(N.CONFLICT, c["type"]), hypothesis=lab(c["label"]), detail=c.get("detail"),
                           actionable=c.get("actionable")) for c in rec["conflicts"]]
    r2 = []
    for x in rec["rounds"]:
        if x["round"] != 2:
            continue
        for a in x["actions"]:
            full = a.get("result") or {}
            res = full.get("result") or {}
            kind, _, arg = a["action"].partition(":")
            target = [lab(t) for t in arg.split("|")] if kind in ("call_pair", "remeasure_strict_qc", "qc_recheck_attention") \
                else arg
            item = dict(id=a["id"], host_question=x.get("question"), consultant=x.get("consultant"), probe=x.get("probe"),
                        action=N.T(N.ACTION, kind), target=target)
            if "lines" in res:
                item.update(favoured=lab(res.get("favoured")), resolved=res.get("resolved"),
                            readout_percentiles={lab(k): (round(v, 3) if v is not None else None)
                                                 for k, v in (res.get("readout_pct") or {}).items()})
            if any(k in res for k in ("strict_myocardium", "effusion_coverage", "ctr")):
                sm, ec, cr = res.get("strict_myocardium") or {}, res.get("effusion_coverage") or {}, res.get("ctr") or {}
                item["new_measurements"] = {
                    N.feature_name("myocardium_hu_mean_strict"): sm.get("myocardium_hu_mean_strict") and round(sm["myocardium_hu_mean_strict"], 1),
                    N.feature_name("myocardium_hu_std_strict"): sm.get("myocardium_hu_std_strict") and round(sm["myocardium_hu_std_strict"], 1),
                    N.feature_name("coverage_fixed"): ec.get("coverage_fixed") and round(ec["coverage_fixed"], 2),
                    N.feature_name("pericardial_effusion_ml"): ec.get("pericardial_effusion_ml") and round(ec["pericardial_effusion_ml"], 1),
                    N.feature_name("ctr_midventricular"): cr.get("ctr_midventricular") and round(cr["ctr_midventricular"], 2)}
            if "available" in res:
                item.update(available=res["available"], note=res.get("note"))
            if kind == "audit_slice":
                item.update(consultant=full.get("consultant"), propagated_to=[lab(l) for l in (x.get("propagated_to") or [])],
                            verdict=N.T(N.VERDICT, res.get("verdict")),
                            checks=[dict(measurement=N.feature_name(c["feature"]),
                                         original=(round(c["original"], 2) if c.get("original") is not None else None),
                                         remeasured_as=N.feature_name(c["remeasure"]),
                                         remeasured=(round(c["remeasured"], 2) if c.get("remeasured") is not None else None),
                                         reproducible=c.get("reproducible")) for c in res.get("checks", [])])
            r2.append(item)
        S["round2_stop"] = (x.get("stop") or {}).get("reason")
    S["round2"] = r2
    d = rec["decision"]
    S["round3"] = dict(triage=N.T(N.STATUS, d["triage"]), abstain=d["abstain"], next_step=d.get("escalate"),
                       hypotheses=[dict(name=lab(h["label"]), fm_p=round(h["fm_p"], 3), posterior=round(h["posterior"], 3),
                                        status=N.T(N.STATUS, h["status"]), conflicts=h["conflict_ids"],
                                        reliability=N.T(N.REL_TIER, (h.get("reliability") or {}).get("tier")),
                                        reliability_reason=N.T(N.REL_REASON, (h.get("reliability") or {}).get("reason")))
                                   for h in d["hypotheses"][:6]],
                       fragility=[dict(drop=N.feature_name(z["drop_finding"]), flips_to=lab(z["flips_to"]))
                                  for z in d.get("fragility", [])],
                       not_assessed=d.get("not_assessed", []))
    return S


def overall(rec):
    d = rec["decision"]
    top = next((h for h in d.get("hypotheses", []) if h["label"] != "healthy"), None)
    ph = next((h["posterior"] for h in d.get("hypotheses", []) if h["label"] == "healthy"), None)
    if d.get("triage") == "abstain":
        return "Abstain: evidence is insufficient to decide whether cardiac disease is present"
    if d.get("triage") == "normal":
        return f"No evidence of cardiac disease (posterior for a healthy heart {ph:.3f}; every disease hypothesis < 0.5)"
    return f"Evidence of cardiac disease: leading hypothesis {lab(top['label'])} (posterior {top['posterior']:.3f})"


def _template(k, S, summary):
    if k == "final":
        r3 = S["round3"]
        lines = [summary["overall"]]
        for h in r3["hypotheses"][:4]:
            lines.append(f"- {h['name']}: posterior {h['posterior']:.3f}, {h['status']}, {h['reliability']}")
        if r3.get("next_step"):
            lines.append("Next step: " + str(r3["next_step"]))
        if r3.get("not_assessed"):
            lines.append("Not assessed: " + "; ".join(r3["not_assessed"][:4]))
        return "\n".join(lines)
    return "(generated directly from the structured record)\n" + json.dumps(S[k], ensure_ascii=False, default=float)[:1500]


def narrate(llm, rec, workers=8):
    S = sections(rec)
    out, jobs = {}, {}
    for k in ["qc", "round0", "round1", "conflicts", "round2", "round3"]:
        if k == "conflicts" and not S["conflicts"]:
            out[k] = dict(text="No conflicts were found.", llm="template", passed=True)
            continue
        if k == "round2" and not S["round2"]:
            out[k] = dict(text="Round 2 was not triggered.", llm="template", passed=True)
            continue
        data = dict(actions=S["round2"], stop=S.get("round2_stop")) if k == "round2" else S[k]
        jobs[k] = (SYS, PROMPTS[k] + "\n" + json.dumps(data, ensure_ascii=False, default=float), 500)
    summary = dict(overall=overall(rec), qc=S["qc"], round0=S["round0"], organ_agents=S["round1"], conflicts=S["conflicts"],
                   round2=S["round2"], round3=S["round3"])
    jobs["final"] = (SYS_FINAL, "Structured consultation summary:\n" + json.dumps(summary, ensure_ascii=False, default=float),
                     1600)

    def call(k, extra=""):
        sysm, user, mt = jobs[k]
        r = llm.chat(sysm, user + extra, None, mt)
        r["text"] = _INDEX_REF.sub("", r["text"])
        return r, fact_check(r["text"], rec)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {k: ex.submit(call, k) for k in jobs}
        for k, f in futs.items():
            r, fc = f.result()
            out[k] = dict(text=r["text"], llm=llm.model_id, prompt_hash=r["prompt_hash"], seconds=r["seconds"],
                          passed=fc["passed"], bad_ids=fc["bad_ids"], unsupported=fc["unsupported_numbers"])
    for k in [k for k in jobs if not out[k]["passed"]]:
        first = out[k]
        r, fc = call(k, correction_note(dict(bad_ids=first["bad_ids"], unsupported_numbers=first["unsupported"])))
        if fc["passed"]:
            out[k] = dict(text=r["text"], llm=llm.model_id, prompt_hash=r["prompt_hash"], seconds=r["seconds"], passed=True,
                          bad_ids=[], unsupported=fc["unsupported_numbers"], regenerated=True)
        else:
            out[k] = dict(text=_template(k, S, summary), llm="template", passed=True, fallback="fact_check_failed_twice",
                          first_attempt=dict(bad_ids=first["bad_ids"], unsupported=first["unsupported"]))
    return out


def narrate_template(rec):
    S = sections(rec)
    summary = dict(overall=overall(rec))
    return {"final": dict(text=_template("final", S, summary), llm="template", passed=True)}
