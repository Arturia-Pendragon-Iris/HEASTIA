import numpy as np

from .config import LABEL_ORGANS, SEG_THRESHOLD

GROUPS = {"myocardium": [0], "chambers": [1, 2, 3, 4], "heart": [0, 1, 2, 3, 4], "pulmonary_artery": [5],
          "aorta": [6], "lungs": [8, 9, 10, 11, 12]}


def pool_masks(cardiac, effusion, pgrid):
    D, H, W = cardiac.shape[1:]
    bd, bh, bw = D // pgrid[0], H // pgrid[1], W // pgrid[2]

    def frac(m):
        m = (m >= SEG_THRESHOLD).astype(np.float32)
        return m.reshape(pgrid[0], bd, pgrid[1], bh, pgrid[2], bw).mean(axis=(1, 3, 5))

    out = {g: np.clip(sum(frac(cardiac[i]) for i in idx), 0, 1) for g, idx in GROUPS.items()}
    if effusion is not None:
        out["pericardial_effusion"] = frac(effusion[1])
        out["pleural_effusion"] = frac(effusion[0])
    return out


def occupancy(attn_grid, organ_fracs):
    a = attn_grid / max(attn_grid.sum(), 1e-9)
    return {g: float((a * f).sum()) for g, f in organ_fracs.items() if f is not None}


def attention_conflicts(status, attn, organ_fracs):
    out, occ_all = [], {}
    for lab, st in status.items():
        if lab not in attn:
            continue
        occ = occupancy(attn[lab], organ_fracs)
        occ_all[lab] = occ
        groups = LABEL_ORGANS.get(lab, ["heart"])
        rel = max(occ.get(g, 0.0) for g in groups)
        base = max(float(organ_fracs[g].mean()) for g in groups if organ_fracs.get(g) is not None)
        if st["pos"] and lab != "healthy" and rel < base:
            out.append(dict(label=lab, relevant_occupancy=rel, chance_level=base, lung_occupancy=occ.get("lungs", 0.0)))
    return out, occ_all
