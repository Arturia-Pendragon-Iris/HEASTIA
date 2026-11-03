import argparse
import os
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from heastia.config import COMPOSITES, INVERTED_COMPOSITES
from heastia.io import read_table
from reference.common import QGRID, load_cohort, numeric, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--calcium", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-per-sex", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12)
    args = ap.parse_args()

    df = load_cohort(args.labels, args.features)
    ref = dict(readouts={}, feature_ref={}, qgrid=QGRID)
    for key, (label, feats) in COMPOSITES.items():
        y_all = target(df, "abnormal" if key in INVERTED_COMPOSITES else label)
        sub, y = df[np.isin(y_all, [0, 1])], y_all[np.isin(y_all, [0, 1])].astype(int)
        X = numeric(sub, [f for f in feats if f in sub.columns])
        X = X[[c for c in X.columns if X[c].isna().mean() <= 0.5]]
        keep = X.notna().any(axis=1).to_numpy()
        X, y = X[keep], y[keep]
        X = X.fillna(X.median())
        sc = StandardScaler().fit(X)
        lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed).fit(sc.transform(X), y)
        s = lr.predict_proba(sc.transform(X))[:, 1]
        neg = np.sort(s[y == 0])
        ref["readouts"][key] = dict(
            feats=list(X.columns), mean=sc.mean_, scale=sc.scale_, coef=lr.coef_[0], intercept=float(lr.intercept_[0]),
            medians=X.median().to_dict(), neg_scores=neg[np.clip((QGRID * (len(neg) - 1)).astype(int), 0, len(neg) - 1)],
            all_scores=np.quantile(s, QGRID), thr_spe90=float(np.percentile(neg, 90)), own_auc=float(roc_auc_score(y, s)),
            n=int(len(y)), direction={f: int(np.sign(c)) for f, c in zip(X.columns, lr.coef_[0])})
        print(f"{key:22s} n={len(y):6d} feats={X.shape[1]:2d} auc={ref['readouts'][key]['own_auc']:.3f}")

    healthy = df[df["healthy"] == 1]
    sex = healthy["sex"].astype(str).str.upper().str[:1] if "sex" in healthy.columns else None
    feat_cols = [c for c in read_table(args.features).columns if c not in ("case_id", "error")]
    for f in feat_cols:
        if f not in healthy.columns:
            continue
        d = {}
        groups = [("ALL", healthy)] if sex is None else [("M", healthy[sex == "M"]), ("F", healthy[sex == "F"]), ("ALL", healthy)]
        for s, part in groups:
            v = numeric(part, [f])[f].dropna().to_numpy()
            if len(v) >= args.min_per_sex:
                d[s] = dict(q=np.quantile(v, QGRID), n=int(len(v)))
        ref["feature_ref"][f] = d
    print(f"feature reference: {len(healthy):,} healthy cases, {len(ref['feature_ref'])} features")

    if args.calcium:
        cac = read_table(args.calcium)
        cac["case_id"] = cac.case_id.astype(str)
        ag = cac[cac.case_id.isin(set(healthy.case_id))]["agatston"]
        ag = ag[np.isfinite(ag.astype(float))].astype(float).to_numpy()
        ref["aicac_ref"] = dict(q=np.quantile(ag, QGRID), n=int(len(ag)), frac_zero=float((ag == 0).mean()))
        print(f"AI-CAC reference: {len(ag):,} healthy cases, {100 * (ag == 0).mean():.1f}% zero")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump(ref, fh)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
