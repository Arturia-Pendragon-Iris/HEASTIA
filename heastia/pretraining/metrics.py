import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def sens_at_spec(y, p, spec_target=0.9):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= (1.0 - spec_target)
    return float(tpr[ok].max()) if ok.any() else 0.0


def spec_at_sens(y, p, sens_target=0.9):
    fpr, tpr, _ = roc_curve(y, p)
    ok = tpr >= sens_target
    return float(1.0 - fpr[ok].min()) if ok.any() else 0.0


def youdens_j(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def score(P, Y, cols):
    rows = []
    for c, name in enumerate(cols):
        m = Y[:, c] != -1
        y, p = Y[m, c], P[m, c]
        row = dict(label=name, n=int(m.sum()), pos=int((y == 1).sum()))
        if len(np.unique(y)) < 2:
            row.update(auc=np.nan, auprc=np.nan, sen_at_spec90=np.nan,
                       spec_at_sen90=np.nan, youden_j=np.nan)
        else:
            row.update(auc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                       sen_at_spec90=sens_at_spec(y, p, 0.9),
                       spec_at_sen90=spec_at_sens(y, p, 0.9),
                       youden_j=youdens_j(y, p))
        rows.append(row)
    return pd.DataFrame(rows)


def report(df):
    lines = [f"{'label':22} {'n':>7} {'pos':>6} {'AUC':>8} {'AUPRC':>8} "
             f"{'SEN@SPEC.90':>12} {'SPEC@SEN.90':>12} {'YoudenJ':>8}"]
    for _, r in df.iterrows():
        lines.append(f"{r.label:22} {r.n:>7,} {r.pos:>6,} {r.auc:>8.4f} {r.auprc:>8.4f} "
                     f"{r.sen_at_spec90:>12.4f} {r.spec_at_sen90:>12.4f} {r.youden_j:>8.4f}")
    lines.append(f"{'MACRO':22} {'':>7} {'':>6} {df.auc.mean():>8.4f} {df.auprc.mean():>8.4f} "
                 f"{df.sen_at_spec90.mean():>12.4f} {df.spec_at_sen90.mean():>12.4f} "
                 f"{df.youden_j.mean():>8.4f}")
    return "\n".join(lines)
