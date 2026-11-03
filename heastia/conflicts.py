from .config import LABELS


def audit(status, readouts, evidence_conf, attention_conf):
    conflicts, n = [], 0
    for e in evidence_conf:
        n += 1
        conflicts.append(dict(id=f"X-{n:02d}", type="evidence", label=e["label"], between=["FM", f"readout:{e['readout']}"],
                              severity=e["severity"],
                              detail=f"FM {'pos' if e['fm_pos'] else 'neg'} vs readout {'pos' if e['readout_pos'] else 'neg'}; "
                                     f"verdict={e['verdict']}",
                              actionable=e["actionable"]))
    for a in attention_conf:
        n += 1
        conflicts.append(dict(id=f"X-{n:02d}", type="attention", label=a["label"], between=["FM:attention", "seg:organ_mask"],
                              severity=float(1 - a["relevant_occupancy"]),
                              detail=f"relevant-organ occupancy {a['relevant_occupancy']:.2f} (chance {a['chance_level']:.2f}), "
                                     f"lungs {a['lung_occupancy']:.2f}",
                              actionable=True))
    hyp_status = {}
    for lab in LABELS:
        st, ro = status.get(lab), readouts.get(lab)
        if st is None:
            continue
        has_conf = any(x["label"] == lab and x["type"] == "evidence" for x in conflicts)
        if ro is None or ro.get("n_imputed", 0) >= max(1, len(ro.get("features", [])) // 2):
            hyp_status[lab] = "indeterminate"
        elif has_conf:
            hyp_status[lab] = "conflict"
        else:
            hyp_status[lab] = "support" if st["pos"] else "support_negative"
    return conflicts, hyp_status
