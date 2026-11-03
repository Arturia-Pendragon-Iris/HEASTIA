import base64
import html as H
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import names as N
from .config import DISEASES, SEG_THRESHOLD
from .fm import risk_tier
from .ledger import build_ledger

CHANNELS = ["heart_myocardium", "heart_atrium_left", "heart_ventricle_left", "heart_atrium_right", "heart_ventricle_right",
            "pulmonary_artery", "aorta"]
COLORS = {"heart_myocardium": "#E06C75", "heart_atrium_left": "#61AFEF", "heart_ventricle_left": "#C678DD",
          "heart_atrium_right": "#98C379", "heart_ventricle_right": "#E5C07B", "pulmonary_artery": "#56B6C2",
          "aorta": "#D19A66", "pericardial_effusion": "#FFFFFF"}
CSS = ("body{font-family:Arial,sans-serif;max-width:1100px;margin:0 auto;padding:24px;color:#1F2A37;background:#F7F8F9;"
       "line-height:1.5;font-size:14px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;color:#2F5D8A;"
       "border-bottom:1px solid #D9DEE3;padding-bottom:4px;margin:26px 0 8px}h3{font-size:14px;margin:14px 0 6px}"
       "h4{font-size:13px;margin:10px 0 4px;color:#5F6B78}table{border-collapse:collapse;width:100%;font-size:12.5px;"
       "background:#fff;margin:6px 0}th,td{border:1px solid #D9DEE3;padding:4px 6px;text-align:left;vertical-align:top}"
       "th{background:#E3ECF5;font-weight:600}table.small{font-size:11.5px}.card{background:#fff;border:1px solid #D9DEE3;"
       "border-radius:8px;padding:10px 14px}.nar{background:#fff;border-left:4px solid #2F5D8A;padding:10px 14px;"
       "margin:8px 0;font-size:13.5px}.muted{color:#5F6B78;font-size:12.5px}.ab{color:#B8762A;font-weight:600}"
       ".warn{color:#C0392B;font-size:12px}details{background:#fff;border:1px solid #D9DEE3;border-radius:8px;"
       "padding:8px 12px;margin:8px 0}summary{cursor:pointer}img{max-width:100%;border:1px solid #D9DEE3;background:#fff}"
       ".overall{font-size:16px;font-weight:600;padding:12px 16px;border-radius:8px;margin:10px 0}"
       ".ov-ok{background:#E0F0E3;color:#1F5A2E}.ov-bad{background:#F8E1DE;color:#7A1F16}.ov-warn{background:#F7EAD3;"
       "color:#6B4A0F}.tier-low{color:#1F5A2E;font-weight:600}.tier-medium{color:#6B4A0F;font-weight:600}"
       ".tier-high{color:#7A1F16;font-weight:600}.banner{background:#F7EAD3;border-left:4px solid #B8762A;"
       "padding:8px 12px;margin:8px 0;font-size:13px}")


def esc(x):
    return H.escape("" if x is None else str(x))


def f2(x, d=2):
    if x is None:
        return "—"
    try:
        return f"{float(x):.{d}f}"
    except Exception:
        return esc(x)


def val(f):
    v, u = N.unit_display(f.get("value"), f.get("unit"))
    return f"{f2(v)} {u or ''}".strip() if v is not None else "—"


def refr(f):
    ref = f.get("ref") or {}
    if not ref:
        return "—"
    lo, _ = N.unit_display(ref.get("p2_5"), f.get("unit"))
    hi, _ = N.unit_display(ref.get("p97_5"), f.get("unit"))
    return f"{f2(lo)}–{f2(hi)} ({ref.get('sex', '')})"


def table(head, rows, cls=""):
    return (f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")


def make_figure(arr, cardiac, effusion, attention, labels):
    win = lambda a: np.clip((a - (40 - 200)) / 400.0, 0, 1)
    heart = (cardiac[0:5] >= SEG_THRESHOLD).any(0) if cardiac is not None else None
    if heart is not None and heart.any():
        lv = cardiac[2] >= SEG_THRESHOLD
        z = int(np.argmax(lv.sum(axis=(0, 1)))) if lv.any() else int(np.median(np.where(heart.any(axis=(0, 1)))[0]))
        y = int(np.median(np.where(heart.any(axis=(0, 2)))[0]))
    else:
        z, y = arr.shape[2] // 2, arr.shape[1] // 2
    n_att = min(3, len(labels))
    fig, ax = plt.subplots(2, 1 + n_att, figsize=(4.2 * (1 + n_att), 8.2))
    ax = np.atleast_2d(ax)
    if ax.shape[0] == 1:
        ax = ax.T
    ax_img, co_img = win(arr[:, :, z].astype(np.float32)), win(arr[:, y, :].T.astype(np.float32))
    masks_ax, masks_co = [], []
    if cardiac is not None:
        for i, name in enumerate(CHANNELS):
            m = cardiac[i] >= SEG_THRESHOLD
            masks_ax.append((m[:, :, z], COLORS[name]))
            masks_co.append((m[:, y, :].T, COLORS[name]))
    if effusion is not None:
        e = effusion[1] >= SEG_THRESHOLD
        masks_ax.append((e[:, :, z], COLORS["pericardial_effusion"]))
        masks_co.append((e[:, y, :].T, COLORS["pericardial_effusion"]))

    def draw(a, img, masks, title, origin):
        a.imshow(img, cmap="gray", origin=origin, vmin=0, vmax=1)
        a.set_title(title, fontsize=10)
        a.axis("off")
        for m, c in masks:
            if m.any():
                a.contour(m.astype(float), levels=[0.5], colors=[c], linewidths=0.8)

    draw(ax[0, 0], ax_img, masks_ax, f"Axial z={z} (W400/L40) + segmentation", "upper")
    draw(ax[1, 0], co_img, masks_co, f"Coronal y={y}", "lower")
    for j, lab in enumerate(labels[:n_att]):
        g = attention.get(lab)
        if g is None:
            ax[0, 1 + j].axis("off")
            ax[1, 1 + j].axis("off")
            continue
        f = [s // n for s, n in zip(arr.shape, g.shape)]
        up = np.repeat(np.repeat(np.repeat(g, f[0], 0), f[1], 1), f[2], 2)
        up = up / max(up.max(), 1e-9)
        name = N.T(N.LABEL, lab)
        for a, img, hm, title, org, hmask in [
                (ax[0, 1 + j], ax_img, up[:, :, z], f"FM attention · {name} (axial)", "upper",
                 heart[:, :, z] if heart is not None else None),
                (ax[1, 1 + j], co_img, up[:, y, :].T, f"FM attention · {name} (coronal)", "lower",
                 heart[:, y, :].T if heart is not None else None)]:
            a.imshow(img, cmap="gray", origin=org, vmin=0, vmax=1)
            a.imshow(hm, cmap="inferno", origin=org, alpha=0.45, vmin=0, vmax=1)
            a.set_title(title, fontsize=10)
            a.axis("off")
            if hmask is not None:
                a.contour(hmask.astype(float), levels=[0.5], colors=["#FFFFFF"], linewidths=0.6)
    fig.legend([Line2D([0], [0], color=c, lw=2) for c in COLORS.values()], [k.replace("heart_", "") for k in COLORS],
               loc="lower center", ncol=8, fontsize=7.5, frameon=False)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode(), z, y


def build_html(rec, arr, cardiac, effusion, attention, narratives, tiers, out_html, meta_row=None):
    L = build_ledger(rec)
    d, ct, r0 = rec["decision"], rec["inputs"]["ct"], L["log"]["round0"]
    lab = lambda l: N.T(N.LABEL, l)
    st = lambda s: N.T(N.STATUS, s)
    fn = N.feature_name
    top_labels = [h["label"] for h in d.get("hypotheses", []) if h["label"] != "healthy"][:3]
    img64, z, y = make_figure(arr, cardiac, effusion, attention, top_labels)

    def nar(k):
        n = narratives.get(k)
        if not n:
            return ""
        badge = "" if n.get("passed") else f'<span class="warn">fact-check failed: {esc(n.get("bad_ids"))} {esc(n.get("unsupported"))}</span>'
        return f'<div class="nar">{esc(n["text"]).replace(chr(10), "<br>")} {badge}</div>'

    parts = []
    top = next((h for h in d.get("hypotheses", []) if h["label"] != "healthy"), None)
    ph = next((h["posterior"] for h in d.get("hypotheses", []) if h["label"] == "healthy"), None)
    if d.get("triage") == "abstain":
        ov, cls = "Abstain: evidence is insufficient to decide whether cardiac disease is present", "ov-warn"
    elif d.get("triage") == "normal":
        ov, cls = (f"Overall: no evidence of cardiac disease (posterior for a healthy heart {f2(ph, 3)}; every disease "
                   f"hypothesis < 0.5)"), "ov-ok"
    else:
        ov, cls = (f"Overall: evidence of cardiac disease, leading hypothesis {lab(top['label'])} (posterior "
                   f"{f2(top['posterior'], 3)}, {st(top['status'])}); next step: {esc(d.get('escalate') or 'clinical correlation')}"), "ov-bad"
    hi = [lab(l) for l in DISEASES if risk_tier(tiers, l, r0["p"][l]) == "high"]
    mid = [lab(l) for l in DISEASES if risk_tier(tiers, l, r0["p"][l]) == "medium"]
    tier_line = (f"FM risk tiers, high: {', '.join(hi) or 'none'}; intermediate: {', '.join(mid) or 'none'}; all others low; "
                 f"healthy call: {N.T(N.TIER, risk_tier(tiers, 'healthy', r0['p']['healthy']))}") if tiers else ""
    parts.append(f'<div class="overall {cls}">{ov}<div class="muted" style="font-weight:400;font-size:13px;margin-top:4px">'
                 f"{tier_line}</div></div>")
    mr = meta_row or {}
    parts.append(f'<h2>Case input</h2><div class="card"><p>{esc(mr.get("sex", ""))} · age {f2(mr.get("age_years"), 0)} · '
                 f'series {esc(ct.get("series", ""))} · slice {f2(ct.get("slice_thickness_mm"))} mm</p></div>')
    qc, iq, sq = ct.get("image_qc", {}), ct.get("image_quality", {}), ct.get("seg_quality", {})
    vm = qc.get("volumes_ml") or {}
    parts.append("<h2>QC gate (before Round 0)</h2>" + nar("qc") + table(["Item", "Value"], [
        ["Gate", "passed" if qc.get("passed") else "rejected"], ["Flags", esc(", ".join(qc.get("flags") or [])) or "—"],
        ["Myocardium / LA / LV / RA / RV volume (mL)", " / ".join(f2(vm.get(k), 0) for k in (
            "heart_myocardium", "heart_atrium_left", "heart_ventricle_left", "heart_atrium_right", "heart_ventricle_right"))],
        ["Lung volume (mL)", f2(vm.get("lung_total_ml"), 0)],
        ["Aorta / LV median HU", f"{f2(vm.get('aorta_median_hu'), 0)} / {f2(vm.get('lv_median_hu'), 0)}"],
        ["Image quality", f"{iq.get('score')} · noise {f2((iq.get('metrics') or {}).get('noise_hu'), 1)} HU · kernel "
                          f"{(iq.get('metrics') or {}).get('kernel')} · {esc(', '.join(iq.get('flags') or [])) or '—'}"],
        ["Segmentation quality", f"{sq.get('score')} · failed: {esc(', '.join(sq.get('failed_structures') or [])) or '—'}"]]))

    def tier_cell(l):
        tr = risk_tier(tiers, l, r0["p"][l])
        return f'<span class="tier-{tr}">{N.T(N.TIER, tr)}</span>' if tr else "—"

    att = r0.get("attention_by_label") or {}
    rows = [[lab(l), tier_cell(l), f2(r0["p"][l], 3), f2(r0["status"][l]["p_rank"], 2),
             "<b>positive</b>" if r0["status"][l]["pos"] else "negative", f2(r0["u1"][l], 2),
             f"{f2((att.get(l) or {}).get('heart'))} / {f2((att.get(l) or {}).get('lungs'))}"]
            for l in sorted(r0["p"], key=lambda k: -r0["p"][k])]
    parts.append("<h2>Round 0 · Foundation-model triage</h2>" + nar("round0")
                 + table(["Hypothesis", "FM risk tier", "p", "rank vs healthy", "call", "U1", "attention heart/lungs"], rows)
                 + f'<p class="muted">Hypotheses: {esc(", ".join(lab(h) for h in r0["hypotheses"]))}</p>')
    parts.append("<h2>Round 1 · Organ-agent evidence</h2>" + nar("round1"))
    for e in L["log"]["organs"]:
        rows = []
        for f in e["findings"]:
            dirs = ", ".join(f"{lab(k)} {'+' if v == 'support' else '−'}" for k, v in (f.get("direction") or {}).items()
                             if v != "indeterminate")
            rows.append([esc(f["id"]), esc(fn(f["measure"])), val(f) if f["status"] == "measured" else f"<i>{st(f['status'])}</i>",
                         refr(f), f2(f.get("percentile"), 3),
                         f'<span class="ab">{st(f["abnormal"])}</span>' if f.get("abnormal") else "", esc(dirs),
                         esc(f.get("reliability_note") or f.get("reason") or "")])
        stance = ", ".join(f"{lab(k)}: {st(v)}" for k, v in (e.get("stance") or {}).items() if v != "indeterminate")
        parts.append(f'<details><summary><b>{esc(N.T(N.ORGAN, e["actor"].replace("agent:", "")))}</b> · stance: '
                     f'{esc(stance) or "—"} · {len(rows)} measurements</summary>'
                     + table(["ID", "Measurement", "Value", "Reference (sex)", "Percentile", "Abnormal", "Direction",
                              "Reliability"], rows, "small") + "</details>")
    rows = [[lab(k), esc(v.get("readout")), f2(v["score"], 3), f2(v["percentile_vs_negative"], 3), st(v["call"]),
             st(v.get("verdict")), esc(v.get("n_imputed"))] for k, v in L["log"]["readouts"].items()]
    parts.append("<h3>Hypothesis layer · disease readouts</h3>"
                 + table(["Hypothesis", "Readout", "Score", "Percentile vs negatives", "Call", "Credential", "Imputed"], rows))
    cf = L["log"]["conflicts"]
    parts.append("<h2>Conflict audit</h2>" + nar("conflicts") + (table(
        ["ID", "Type", "Hypothesis", "Detail", "Actionable"],
        [[esc(c["id"]), N.T(N.CONFLICT, c["type"]), lab(c["label"]), esc(c.get("detail")), "yes" if c.get("actionable") else "no"]
         for c in cf]) if cf else ""))
    parts.append("<h2>Round 2 · Targeted evidence</h2>" + nar("round2"))
    for x in L["log"]["round2"]:
        rows = []
        for a in x.get("actions", []):
            res = (a.get("result") or {}).get("result") or {}
            kind, _, arg = a["action"].partition(":")
            target = " ↔ ".join(lab(t) for t in arg.split("|")) if kind in ("call_pair", "remeasure_strict_qc",
                                                                           "qc_recheck_attention") else esc(arg)
            if kind == "audit_slice":
                chk = "; ".join(f"{fn(c['feature'])} {f2(c.get('original'))} → {fn(c['remeasure'])} {f2(c.get('remeasured'))}"
                                + (f" (Δ {f2(c.get('diff'))}, tol. [{f2(c['tol'][0])}, {f2(c['tol'][1])}] "
                                   f"{'✓' if c.get('reproducible') else '✗'})" if c.get("status") == "compared" else "")
                                for c in res.get("checks", []))
                outcome = f"<b>{N.T(N.VERDICT, res.get('verdict'))}</b> · {esc(chk)}"
            elif "lines" in res:
                outcome = f"favours {lab(res.get('favoured'))} · {'resolved' if res.get('resolved') else 'unresolved'}"
            elif any(k in res for k in ("strict_myocardium", "effusion_coverage", "ctr")):
                sm, ec, cr = res.get("strict_myocardium", {}), res.get("effusion_coverage", {}), res.get("ctr", {})
                outcome = (f"{fn('myocardium_hu_mean_strict')} {f2(sm.get('myocardium_hu_mean_strict'), 1)} ± "
                           f"{f2(sm.get('myocardium_hu_std_strict'), 1)} HU; {fn('coverage_fixed')} {f2(ec.get('coverage_fixed'))}; "
                           f"{fn('ctr_midventricular')} {f2(cr.get('ctr_midventricular'))}")
            elif "per_vessel" in res:
                pv = res["per_vessel"]
                outcome = " / ".join(f"{fn('agatston_' + v)} {pv[v]}" for v in ("LM", "LAD", "LCx", "RCA")) \
                    + f" · {fn('agatston_non_coronary')} {pv['non_coronary']}"
            else:
                outcome = esc(res.get("note") or "")
            rows.append([esc(a["id"]), N.T(N.ACTION, kind), target, esc((x.get("host") or {}).get("expected_effect")),
                         esc(x.get("realised_effect")), outcome])
        if x.get("question"):
            parts.append(f'<p><b>Host question</b> {esc(x.get("question"))} · <span class="muted">Consultant: '
                         f'{esc(x.get("consultant"))} · probe: {esc(x.get("probe"))}</span></p>')
        parts.append(f'<p class="muted">stop: {esc((x.get("stop") or {}).get("reason"))}</p>'
                     + table(["ID", "Action", "Target", "Expected effect", "Realised effect", "Outcome"], rows))

    def relc(h):
        rl = h.get("reliability") or {}
        if not rl:
            return "—"
        return (f"<b>{N.T(N.REL_TIER, rl.get('tier'))}</b> · {N.T(N.REL_REASON, rl.get('reason'))}"
                + (" · conflict verified by re-measurement" if rl.get("readout_verified") and rl.get("reason") == "conflict" else ""))

    rows = [[lab(h["label"]), f2(h["fm_p"], 3), f2(h["posterior"], 3), "supported" if h["posterior"] >= 0.5 else "not supported",
             relc(h), st(h["status"]), esc(", ".join(h["conflict_ids"])) or "—"] for h in d["hypotheses"]]
    frag = ", ".join(f"{fn(z['drop_finding'])} → {lab(z['flips_to'])}" for z in d.get("fragility", [])) or "no flip"
    parts.append("<h2>Round 3 · Fusion and triage</h2>" + nar("round3")
                 + f'<p><b>Triage: {st(d["triage"])}</b> · next step: {esc(d.get("escalate") or "—")}</p>'
                 + table(["Hypothesis", "FM p", "Posterior", "Conclusion", "Reliability (evidence strength)",
                          "Consultation status", "Conflicts"], rows)
                 + '<p class="muted">Reliability = evidence strength of the fused log-odds |z|: ≥3 High, 1–3 Moderate, <1 Low; '
                   "High is downgraded to Moderate on an evidence conflict, single-source dependence, or a non-reproducible "
                   "readout measurement.</p>"
                 + f'<p class="muted">Fragility: {esc(frag)}</p><p class="muted">Not assessed: '
                   f'{esc("; ".join(d.get("not_assessed", [])))}</p>')
    parts.append(f'<h2>Images, segmentation and FM attention</h2><img src="data:image/png;base64,{img64}" alt="CT">'
                 f'<p class="muted">Axial at the largest-LV slice z={z}, coronal through the heart centre y={y}; contours = '
                 "segmentation, heat map = FM attention for the hypothesis (upsampled), white = heart.</p>")
    parts.append("<h2>Evidence ledger by hypothesis</h2>")
    head = ["Source", "Value", "Reference", "Percentile", "Note"]

    def row(it):
        if it["kind"] == "finding":
            return [f"{N.T(N.ORGAN, it['organ'])} · {esc(fn(it['measure']))} [{esc(it['id'])}]", val(it), refr(it),
                    f2(it.get("percentile"), 3), esc(it.get("note") or "")]
        if it["kind"] == "readout_term":
            return [f"readout term · {esc(fn(it['measure']))}", val(it), "—", f2(it.get("percentile"), 3),
                    f"contribution {it['contribution']:+.2f}"]
        if it["kind"] == "fm":
            return ["Foundation model", f"p = {f2(it['p'], 3)}", "rank vs healthy", f2(it["rank"], 2),
                    f"attention on heart {f2((it.get('attention') or {}).get('heart'))}"]
        return [esc(it), "", "", "", ""]

    for l in L["hypotheses"]:
        g = L["ledger"][l]
        fu = g["fusion"]
        bnd = N.BOUNDARY.get(l, "")
        parts.append(f'<details open><summary><b>{lab(l)}</b> · posterior {f2(fu.get("posterior"), 3)} · {st(fu.get("status"))} '
                     f'· for {len(g["support"])} / against {len(g["against"])} / uncertain {len(g["uncertain"])}</summary>'
                     + (f'<div class="banner">Imaging boundary: {esc(bnd)}</div>' if bnd else "")
                     + "<h4>Supporting evidence</h4>"
                     + (table(head, [row(it) for it in g["support"]], "small") if g["support"] else '<p class="muted">—</p>')
                     + "<h4>Opposing evidence</h4>"
                     + (table(head, [row(it) for it in g["against"]], "small") if g["against"] else '<p class="muted">—</p>')
                     + ("<h4>Uncertain / not measurable</h4>" + table(head, [row(it) for it in g["uncertain"]], "small")
                        if g["uncertain"] else "") + "</details>")
    parts.append("<h2>Consultation conclusion</h2>" + nar("final"))
    page = (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>HEASTIA consultation · {esc(rec['case_id'])}</title><style>{CSS}</style></head><body>"
            f"<h1>HEASTIA consultation report · {esc(rec['case_id'])}</h1>"
            '<div class="banner">Evidence first: for every hypothesis, what supports it, what opposes it, what could not be '
            "measured. The physician decides.</div>" + "\n".join(parts) + "</body></html>")
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(page)
    return out_html
