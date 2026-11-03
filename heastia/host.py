import json

from .config import ESCALATE, GAMMA, LEDGER_CONFLICT_MIN, MAX_BUDGET, PAIRS, RECON_FRAC, REMEASURE_MAP
from .conflicts import audit
from .fusion import evidence_tier, fuse, logit, readout_term, readout_votes
from .slices import CONSULTANTS, HOME, domain, slice_features, users_of

TOOL_ORDER = ["audit_slice", "call_pair", "remeasure_strict_qc", "qc_recheck_attention", "per_vessel_calcium"]
EXP_VOI = {"audit_slice": 0.10, "call_pair": 0.10, "remeasure_strict_qc": 0.05, "qc_recheck_attention": 0.04,
           "per_vessel_calcium": 0.06}
STRICT_PROBE = {"myocardial": "strict_qc:myocardium_hu_eroded", "chamber": "strict_qc:ctr_midventricular",
                "pericardial": "strict_qc:effusion_coverage_fixed"}
STRICT_KEY = {"myocardial": "strict_myocardium", "chamber": "ctr", "pericardial": "effusion_coverage"}
SYNONYMS = {"hcm": ("hcm", "hypertroph"), "dcm": ("dcm", "dilated"), "cad": ("cad", "coronary", "calci"),
            "cardiomegaly": ("cardiomegaly", "enlarg", "chamber", "ctr"), "hypertension": ("hypertens",),
            "pericarditis": ("pericarditis",), "pericardial_effusion": ("effusion",), "myocarditis": ("myocard",),
            "healthy": ("normal", "healthy")}
EFFECT = {"call": "change_call", "tier": "change_tier", "report": "report_only"}

HOST_SYSTEM = (
    "You are the Consultation Host of HEASTIA, a cardiac consultation system on non-contrast chest CT. You plan the "
    "investigation of an already-scored case. The diagnostic calls come from a frozen fusion rule; you cannot change "
    "numbers, invent tools or evidence. Each legal action lists its maximal effect: 'call' = may flip a supported/refuted "
    "call, 'tier' = may change only the evidence strength, 'report' = adds evidence for the physician without changing any "
    "number. Spend actions where an unresolved question could change the conclusion or its reliability; report-only "
    "actions are worthwhile only when they add clinically useful detail. decision_relevant = the action may flip a call, "
    "or it re-measures a readout that conflicts with the FM; a stop is accepted only when no decision_relevant action is "
    "left. Among the rest, choose only what is worth the physician's attention, otherwise stop. Before acting, state what "
    "you expect the action to show. Answer in JSON only."
    " Each disease readout is a ledger of Consultant slices (myocardial, chamber, pericardial, vascular, thoracic): "
    "readout term = offset + sum of slices. audit_slice:<disease>|<consultant> asks that Consultant to re-measure the "
    "inputs it owns; the result is shared by every readout that uses those inputs. When a readout conflicts with the FM, "
    "audit the slice that carries the conflicting push.")
HOST_SCHEMA = {"type": "object", "properties": {
    "stop": {"type": "boolean", "description": "true = end the investigation now"},
    "chosen": {"type": "string", "description": "id of one legal action (ignored when stop is true)"},
    "question": {"type": "string", "description": "the clinical question this action answers, one full English sentence (not an id)"},
    "expected_effect": {"type": "string", "enum": ["change_call", "change_tier", "report_only", "no_change"]},
    "expected_finding": {"type": "string", "description": "what you expect the action to show, one sentence"},
    "rationale": {"type": "string", "description": "one or two sentences"}},
    "required": ["stop", "chosen", "question", "expected_effect", "expected_finding", "rationale"]}


def consultant_and_probe(action):
    kind, _, arg = action.partition(":")
    if kind == "audit_slice":
        lab, d = arg.split("|")
        return d, f"audit_slice:{d}:inputs_of:{lab}"
    if kind == "call_pair":
        a, b = arg.split("|")
        return "+".join(sorted({HOME[a], HOME[b]})), f"discriminate_pair:{a}|{b}"
    if kind == "per_vessel_calcium":
        return "vascular", "refine:per_vessel_calcium"
    if kind == "remeasure_strict_qc":
        c = HOME.get(arg.split("|")[0], "chamber")
        return c, STRICT_PROBE.get(c, "strict_qc")
    if kind == "qc_recheck_attention":
        return "qc", "recheck:attention_occupancy"
    return "host", kind


def restrict_result(result, consultant):
    key = STRICT_KEY.get(consultant)
    if result.get("kind") != "remeasure_strict_qc" or key is None:
        return result
    owner = lambda m: "strict_myocardium" if "myocardium" in m else ("ctr" if "ctr" in m else "effusion_coverage")
    return dict(result, result={k: v for k, v in result["result"].items() if k == key},
                new_findings=[f for f in result.get("new_findings", []) if owner(f["measure"]) == key])


def question_text(action):
    kind, _, arg = action.partition(":")
    return {"call_pair": f"Which of {arg.replace('|', ' vs ')} does the discriminating evidence favour?",
            "remeasure_strict_qc": f"Does the readout evidence for {arg} survive strict-QC re-measurement?",
            "per_vessel_calcium": "How is the coronary calcium distributed per vessel?",
            "qc_recheck_attention": f"Is the FM attention for {arg} on the relevant organ?",
            "audit_slice": f"Are the {arg.split('|')[-1]} measurements behind the {arg.split('|')[0]} readout reproducible "
                           f"on re-measurement?"}.get(kind, action)


def mentions_target(question, action):
    if not question or not isinstance(question, str):
        return False
    kind, _, arg = action.partition(":")
    q = question.lower()
    labs = [l for l in arg.split("|") if l in SYNONYMS]
    if not labs:
        return True
    hit = [any(k in q for k in SYNONYMS[l]) for l in labs]
    return all(hit) if kind == "call_pair" else any(hit)


def ledger_conflicts(status, readouts, toolkit):
    out = []
    for lab, ro in readouts.items():
        if lab not in status or not readout_votes(ro) or ro.get("verify_closed") or not toolkit.verifiable(ro):
            continue
        t_fm, t_ro = logit(status[lab]["p"]), readout_term(ro)
        if (t_fm > 0) != (t_ro > 0) and abs(t_fm) >= LEDGER_CONFLICT_MIN and abs(t_ro) >= LEDGER_CONFLICT_MIN:
            out.append((lab, min(abs(t_fm), abs(t_ro))))
    return sorted(out, key=lambda x: -x[1])


def open_questions(dec, conflicts, status, readouts, toolkit):
    hs = {h["label"]: h["status"] for h in dec["hypotheses"]}
    U = [dict(kind="ledger_conflict", label=lab, id=f"LC-{lab}") for lab, _ in ledger_conflicts(status, readouts, toolkit)]
    for c in conflicts:
        if c.get("actionable") and c["type"] in ("evidence", "attention") and hs.get(c["label"]) == "conflicted":
            U.append(dict(kind=c["type"], label=c["label"], id=c["id"]))
    return U


def _active(st, dec, lab):
    post = next((h["posterior"] for h in dec["hypotheses"] if h["label"] == lab), 0.0)
    return bool(st[lab]["pos"] or post >= 0.5)


def legal_actions(st, ro, conflicts, dec, executed, unlocked, blocked, toolkit):
    acts = []
    conf_labels = sorted({x["label"] for x in conflicts if x["type"] == "evidence" and x.get("actionable")},
                         key=lambda l: RECON_FRAC[l])
    att_labels = sorted({x["label"] for x in conflicts if x["type"] == "attention"})
    ledger = dict(ledger_conflicts(st, ro, toolkit))
    H = {h["label"]: h for h in dec["hypotheses"]}
    for lab, r in ro.items():
        if not (readout_votes(r) and toolkit.verifiable(r) and not r.get("verify_closed")):
            continue
        sl, t_ro, done = H[lab].get("readout_slices", {}), H[lab]["ledger"]["readout"], r.get("feature_audit", {})
        total = max(sum(abs(x) for x in sl.values()), 1e-9)
        for d in CONSULTANTS:
            if not [f for f in toolkit.verifiable(r) if domain(f) == d and f not in done]:
                continue
            v = sl.get(d, 0.0)
            acts.append(dict(action=f"audit_slice:{lab}|{d}", ledger_conflict=lab in ledger and v * t_ro > 0,
                             strength=abs(v), slice_value=v, slice_share=abs(v) / total))
    for a, b in PAIRS:
        both = st[a]["pos"] and st[b]["pos"]
        close = abs(st[a]["p"] - st[b]["p"]) < 0.15 and (st[a]["pos"] or st[b]["pos"])
        crossed = (st[a]["pos"] and b in conf_labels) or (st[b]["pos"] and a in conf_labels)
        if both or close or crossed or a in unlocked or b in unlocked or _active(st, dec, a) or _active(st, dec, b):
            acts.append(dict(action=f"call_pair:{a}|{b}"))
    labs = [l for l in conf_labels if l not in blocked]
    if labs:
        acts.append(dict(action="remeasure_strict_qc:" + "|".join(labs)))
    for lab in sorted(set(att_labels) | {l for l, why in unlocked.items() if why == "not_reproducible"}):
        acts.append(dict(action=f"qc_recheck_attention:{lab}"))
    if st["cad"]["pos"] or ro.get("cad", {}).get("call") == "support":
        acts.append(dict(action="per_vessel_calcium:cad"))
    out, seen = [], set(executed)
    for a in sorted(acts, key=lambda a: TOOL_ORDER.index(a["action"].split(":")[0])):
        kind, _, arg = a["action"].partition(":")
        if a["action"] in seen:
            continue
        if kind in ("audit_slice", "call_pair", "remeasure_strict_qc") and any(l in blocked for l in arg.split("|")):
            continue
        seen.add(a["action"])
        out.append(a)
    return out


def _tier(terms, z, nr):
    return evidence_tier(terms, z, not_reproducible=nr)["tier"]


def effect_bound(a, dec):
    H = {h["label"]: h for h in dec["hypotheses"]}
    kind, _, arg = a["action"].partition(":")
    if kind == "call_pair":
        best = "report"
        for lab in arg.split("|"):
            h = H[lab]
            t = dict(h["ledger"])
            z0 = t.pop("z")
            nr = h["reliability"]["reason"] == "measurement_not_reproducible"
            tt = dict(t, pair=-GAMMA)
            z = sum(tt.values())
            if (z >= 0) != (z0 >= 0):
                return "call"
            if _tier(tt, z, nr) != h["reliability"]["tier"]:
                best = "tier"
        return best
    if kind == "audit_slice":
        h = H[arg.split("|")[0]]
        t = dict(h["ledger"])
        z0 = t.pop("z")
        return "tier" if _tier(t, z0, True) != h["reliability"]["tier"] else "report"
    return "report"


def rules_rank(acts):
    def voi(a):
        kind, _, arg = a["action"].partition(":")
        if kind == "call_pair":
            x, y = arg.split("|")
            return EXP_VOI["call_pair"] * (1 - min(RECON_FRAC[x], RECON_FRAC[y]) + 0.5)
        if kind == "audit_slice":
            return EXP_VOI["audit_slice"] if a.get("ledger_conflict") else 0.02
        return EXP_VOI.get(kind, 0.0)
    return sorted(acts, key=lambda a: (-voi(a), -a.get("strength", 0.0)))


def state_json(dec, conflicts, U, acts, history, pending, budget_left, ro, tiers, toolkit):
    hyps = []
    for h in dec["hypotheses"]:
        r = ro.get(h["label"], {})
        item = dict(label=h["label"], fm_tier=tiers.get(h["label"]), posterior=round(h["posterior"], 3),
                    call=("supported" if h["posterior"] >= 0.5 else "refuted"), evidence_tier=h["reliability"]["tier"],
                    tier_reason=h["reliability"]["reason"], ledger={k: round(v, 2) for k, v in h["ledger"].items()},
                    readout=("votes" if readout_votes(r) else "no_vote") + (", verified" if r.get("readout_verified") else "")
                    + (", not_reproducible" if r.get("not_reproducible") else ""))
        if h.get("readout_slices"):
            item["readout_slices"] = {d: round(v, 2) for d, v in sorted(h["readout_slices"].items(), key=lambda kv: -abs(kv[1]))}
            item["slices_without_probe"] = sorted(d for d in h["readout_slices"]
                                                  if not any(domain(f) == d for f in toolkit.verifiable(r)))
        hyps.append(item)
    cf = [dict(id=c["id"], type=c["type"], hypothesis=c["label"], detail=c.get("detail")) for c in conflicts]
    la = []
    for a in acts:
        c, p = consultant_and_probe(a["action"])
        extra = {"slice_value": round(a["slice_value"], 2), "slice_share": round(a["slice_share"], 2)} if "slice_value" in a else {}
        la.append(dict(id=a["id"], action=a["action"], consultant=c, probe=p, max_effect=a["bound"],
                       decision_relevant=a["decision_relevant"], **extra))
    return json.dumps(dict(hypotheses=hyps, conflicts=cf, unresolved_questions=U, legal_actions=la, history=history,
                           pending=pending, budget_left=budget_left), ensure_ascii=False)


def _calls(dec):
    return {h["label"]: h["posterior"] >= 0.5 for h in dec["hypotheses"]}


def _tiers(dec):
    return {h["label"]: h["reliability"]["tier"] for h in dec["hypotheses"]}


def _realised(before, after, new):
    if _calls(before) != _calls(after):
        return "change_call"
    if _tiers(before) != _tiers(after):
        return "change_tier"
    return "report_only" if new else "no_change"


def _discriminator_net(lab, findings):
    n = 0
    for f in findings.values():
        d = (f.get("direction") or {}).get(lab)
        n += 1 if d == "support" else (-1 if d == "refute" else 0)
    return n


def resolve_with_findings(result, findings):
    res = result["result"]
    a, b = result["pair"]
    d = _discriminator_net(a, findings) - _discriminator_net(b, findings)
    res["discriminator_net"] = d
    if res["resolved"] and abs(d) >= 2 and ((d > 0) != (res["favoured"] == a)):
        res.update(resolved=False, by_findings="veto")
    elif not res["resolved"] and abs(d) >= 2:
        res.update(resolved=True, favoured=(a if d > 0 else b), by_findings="resolved")
    return result


def refill_imputed(ro, fv, readouts_obj, strict_values, toolkit):
    changed = []
    for lab, r in ro.items():
        if not r.get("xgb_imputed"):
            continue
        fill = {}
        for f in r["xgb_imputed"]:
            m = REMEASURE_MAP.get(f, (None, None))[1]
            if m in strict_values and f in toolkit.tol:
                fill[f] = strict_values[m] - toolkit.tol[f]["median_diff"]
        if not fill:
            continue
        keep = {k: r[k] for k in ("not_reproducible", "readout_verified", "verify_closed", "not_reproducible_features")
                if k in r}
        r.update(readouts_obj.xgb_score(lab, dict(fv, **fill)))
        r.update(keep)
        r["refilled"] = sorted(fill)
        changed.append(lab)
    return changed


def summary(result):
    k, r = result.get("kind"), result.get("result") or {}
    if k == "audit_slice":
        return f"audit {result['consultant']} slice of {result['label']}: {r.get('verdict')}"
    if k == "call_pair":
        return f"pair {'|'.join(result['pair'])}: resolved={r.get('resolved')} favoured={r.get('favoured')}"
    if k == "per_vessel_calcium":
        return "per-vessel calcium " + ("available" if r.get("available") else "unavailable")
    return k or "unknown"


def _apply_audit(result, ro, toolkit, unlocked, blocked, pending, st):
    lab, d, verdict = result["label"], result["consultant"], result["result"]["verdict"]
    comp = [c for c in result["result"]["checks"] if c.get("status") == "compared"]
    touched = set()
    for c in comp:
        for L in users_of(c["feature"], ro):
            ro[L].setdefault("feature_audit", {})[c["feature"]] = c["reproducible"]
            touched.add(L)
    if not comp:
        ro[lab].setdefault("feature_audit", {}).update(
            {f: None for f in slice_features(ro[lab], d) if f in toolkit.verifiable(ro[lab])})
        touched.add(lab)
    for L in touched:
        fa = ro[L].setdefault("feature_audit", {})
        bad = sorted(f for f, ok in fa.items() if ok is False)
        if bad:
            ro[L]["not_reproducible"] = True
            ro[L]["not_reproducible_features"] = bad
        if all(f in fa for f in toolkit.verifiable(ro[L])):
            ro[L]["verify_closed"] = True
            if not bad and any(ok for ok in fa.values()):
                ro[L]["readout_verified"] = True
    transition = None
    if verdict == "not_reproducible":
        unlocked[lab] = "not_reproducible"
        blocked.discard(lab)
        transition = f"{lab}: {d} slice not reproducible -> alternative evidence (other slices / pair / attention)"
    elif verdict == "verified" and lab in dict(ledger_conflicts(st, {lab: dict(ro[lab], verify_closed=False)}, toolkit)):
        unlocked[lab] = "verified"
        transition = f"{lab}: {d} slice verified, conflict persists -> related-hypothesis comparison"
    elif verdict == "not_measurable" and ro[lab].get("verify_closed") and not ro[lab].get("readout_verified") \
            and not ro[lab].get("not_reproducible"):
        blocked.add(lab)
        transition = f"{lab}: inputs not obtainable -> branch closed"
        pending.append(dict(label=lab, item="readout inputs could not be re-measured", further=ESCALATE.get(lab)))
    return transition, sorted(touched - {lab})


def run_host(llm, st, ro, ev_conf, att_conf, case, findings, tiers, readouts_obj, toolkit, qc_passed=True,
             max_budget=MAX_BUDGET):
    arr, card, eff, fv, case_id = case["arr"], case["cardiac"], case["effusion"], case["feats"], case["case_id"]
    conflicts, hyp_status = audit(st, ro, ev_conf, att_conf)
    dec = fuse(st, ro, hyp_status, conflicts, [], qc_passed)
    entries, executed, history, pending, unlocked, blocked, strict_values = [], set(), [], [], {}, set(), {}
    policy = "llm" if llm is not None else "rules"
    stop = None
    for t in range(1, max_budget + 1):
        acts = legal_actions(st, ro, conflicts, dec, executed, unlocked, blocked, toolkit)
        U = open_questions(dec, conflicts, st, ro, toolkit)
        if not acts:
            stop = "no_legal_action"
            break
        for i, a in enumerate(acts):
            a["id"] = f"R2-T{t}-{i + 1}"
            a["bound"] = effect_bound(a, dec)
            a["decision_relevant"] = a["bound"] == "call" or (a["action"].startswith("audit_slice") and a.get("ledger_conflict", False))
        relevant = [a for a in acts if a["decision_relevant"]]
        rules_top = rules_rank(relevant or acts)[0]
        log = dict(policy=policy, rules_top=rules_top["action"], n_legal=len(acts), n_relevant=len(relevant))
        chosen = None
        if llm is None:
            if not relevant:
                stop = "nothing_decision_relevant"
            else:
                chosen = rules_top
                log["constraint"] = "rules"
        else:
            try:
                r = llm.chat_json(HOST_SYSTEM, state_json(dec, conflicts, U, acts, history, pending, max_budget - t + 1,
                                                          ro, tiers, toolkit), HOST_SCHEMA, max_tokens=1500)
                js = r.get("json") or {}
                log.update(prompt_hash=r.get("prompt_hash"), seconds=r.get("seconds"), finish=r.get("finish"),
                           parsed=bool(js), rationale=js.get("rationale"), expected_effect=js.get("expected_effect"),
                           expected_finding=js.get("expected_finding"), suggest_stop=bool(js.get("stop")))
                if js.get("stop"):
                    if not relevant:
                        stop = "host_stop"
                        log["constraint"] = "stop_honoured"
                    else:
                        chosen = rules_rank(relevant)[0]
                        log["constraint"] = "stop_overridden_decision_relevant_left"
                else:
                    chosen = next((a for a in acts if a["id"] == js.get("chosen")), None)
                    log["constraint"] = "accepted" if chosen else "invalid_choice_fallback"
                    if chosen is None:
                        if not relevant:
                            stop = "nothing_decision_relevant"
                        else:
                            chosen = rules_rank(relevant)[0]
                q = js.get("question")
                log["question"] = q if (chosen and log["constraint"] == "accepted" and mentions_target(q, chosen["action"])) \
                    else (question_text(chosen["action"]) if chosen else None)
            except Exception as e:
                log.update(constraint="llm_error_fallback", error=repr(e)[:160])
                if not relevant:
                    stop = "nothing_decision_relevant"
                else:
                    chosen = rules_top
        if stop:
            if entries:
                entries[-1].setdefault("host_stop_log", log)
            break
        if "question" not in log:
            log["question"] = question_text(chosen["action"])
        log["agreement_with_rules"] = chosen["action"] == rules_top["action"]
        consultant, probe = consultant_and_probe(chosen["action"])
        before = dec
        result = restrict_result(toolkit.run(chosen["action"], arr, card, eff, fv, ro, findings, case_id), consultant)
        kind = result.get("kind")
        new = result.get("new_findings") or []
        for nf in new:
            findings[nf["measure"]] = nf
            if isinstance(nf.get("value"), (int, float)):
                strict_values[nf["measure"]] = nf["value"]
        for grp in (result.get("result") or {}).values():
            if isinstance(grp, dict):
                strict_values.update({k: v for k, v in grp.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        executed.add(chosen["action"])
        transition, propagated = None, []
        if kind == "audit_slice":
            transition, propagated = _apply_audit(result, ro, toolkit, unlocked, blocked, pending, st)
        if kind == "call_pair":
            result = resolve_with_findings(result, findings)
            if not result["result"]["resolved"]:
                pending.append(dict(label="|".join(result["pair"]), item="differential unresolved on CT",
                                    further=" / ".join(sorted({ESCALATE[x] for x in result["pair"]}))))
        refilled = refill_imputed(ro, fv, readouts_obj, strict_values, toolkit)
        chosen = dict(chosen, id=f"R2-A{t}", result=result)
        entry = dict(round=2, actor="host", iteration=t, policy=policy, question=log.get("question"), host=log,
                     candidates=[dict(id=a["id"], action=a["action"], max_effect=a["bound"],
                                      decision_relevant=a["decision_relevant"]) for a in acts],
                     consultant=consultant, probe=probe, actions=[chosen], unresolved_before=U, transition=transition,
                     refilled=refilled, propagated_to=propagated)
        conflicts, hyp_status = audit(st, ro, ev_conf, att_conf)
        dec = fuse(st, ro, hyp_status, conflicts, entries + [entry], qc_passed)
        realised = _realised(before, dec, bool(new) or kind in ("call_pair", "audit_slice"))
        entry["slices_after"] = {h["label"]: {k: round(v, 3) for k, v in h.get("readout_slices", {}).items()}
                                 for h in dec["hypotheses"] if h.get("readout_slices")}
        entry.update(state_before=dict(calls=_calls(before), tiers=_tiers(before)),
                     state_after=dict(calls=_calls(dec), tiers=_tiers(dec)), realised_effect=realised,
                     prediction_match=(log.get("expected_effect") == realised) if log.get("expected_effect") else None,
                     state_changed=realised != "no_change")
        entries.append(entry)
        history.append(dict(action=chosen["action"], realised_effect=realised, summary=summary(result)))
    if stop is None:
        stop = "budget_exhausted"
    if entries:
        entries[-1]["stop"] = dict(reason=stop, budget_calls=len(entries), pending=pending)
    return entries, conflicts, hyp_status, dec, dict(policy=policy, entered=bool(entries), stop=stop,
                                                     max_budget=max_budget, pending=pending)
