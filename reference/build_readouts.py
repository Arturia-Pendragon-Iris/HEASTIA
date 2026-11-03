import argparse
import json
import os

import numpy as np
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from heastia.config import LABELS, READOUT_FEATURES
from reference.common import load_cohort, numeric, target


def model(seed):
    return xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=1.0, min_child_weight=5, tree_method="hist", n_jobs=16, random_state=seed,
                             verbosity=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_cohort(args.labels, args.features)
    os.makedirs(args.out, exist_ok=True)
    params = {}
    for lab in LABELS:
        feats = READOUT_FEATURES[lab]
        y_all = target(df, lab)
        m = np.isin(y_all, [0, 1])
        sub, y = df[m].reset_index(drop=True), y_all[m].astype(int)
        X = numeric(sub, feats).reindex(columns=feats).to_numpy(float)
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=args.folds).split(X, y, sub.patient_id):
            oof[te] = model(args.seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        model(args.seed).fit(X, y).save_model(os.path.join(args.out, f"xgb_{lab}.json"))
        neg = np.sort(oof[y == 0])
        params[lab] = dict(feats=feats, neg_scores=neg.tolist())
        print(f"{lab:22s} n={len(y):6d} pos={int(y.sum()):5d} spe90 boundary={np.quantile(neg, 0.90):.3f}")
    with open(os.path.join(args.out, "params.json"), "w") as fh:
        json.dump(params, fh)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
