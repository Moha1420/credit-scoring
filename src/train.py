"""Train scorecard (production) + LightGBM (challenger), evaluate, save artifacts."""
import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

from .config import RAW, MODELS, REPORTS, TARGET, CUTOFF_SCORE
from .features import clean_and_engineer
from .metrics import summarize
from .scorecard import Scorecard


def main(seed=42):
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    df = pd.read_csv(RAW, index_col=0)
    y = df[TARGET].values
    X = clean_and_engineer(df)
    # No date column in this dataset -> stratified split (use a time split if you have dates)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=seed)

    # --- Production model: WoE logistic scorecard
    sc = Scorecard().fit(Xtr, ytr)
    res = {"scorecard": summarize(yte, sc.predict_pd(Xte))}

    # --- Challenger: LightGBM with early stopping + isotonic calibration
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    gbm = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.03, num_leaves=31,
                             min_child_samples=100, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, scale_pos_weight=spw, random_state=seed, verbose=-1)
    gbm.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)])
    raw_p = gbm.predict_proba(Xte)[:, 1]
    res["lightgbm_uncalibrated"] = summarize(yte, raw_p)
    # Re-fit an unweighted model for calibration (class weights distort probabilities)
    gbm_u = lgb.LGBMClassifier(n_estimators=gbm.best_iteration_, learning_rate=0.03, num_leaves=31,
                               min_child_samples=100, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=seed, verbose=-1)
    cal = CalibratedClassifierCV(gbm_u, method="isotonic", cv=3).fit(Xtr, ytr)
    res["lightgbm_calibrated"] = summarize(yte, cal.predict_proba(Xte)[:, 1])

    # --- Cutoff + business view
    s_te = sc.score(Xte)
    approve = s_te >= CUTOFF_SCORE
    res["policy"] = {"cutoff_score": CUTOFF_SCORE,
                     "approval_rate": float(approve.mean()),
                     "bad_rate_approved": float(yte[approve].mean()),
                     "bad_rate_declined": float(yte[~approve].mean())}

    # --- Fairness / sanity by age band (age is a sensitive attribute: monitor, and review its use)
    bands = pd.cut(Xte["age"], [0, 30, 40, 50, 60, 120]).astype(str)
    fair = pd.DataFrame({"band": bands.values, "approve": approve, "bad": yte}).groupby("band").agg(
        n=("bad", "size"), approval_rate=("approve", "mean"), bad_rate=("bad", "mean"))
    fair.to_csv(REPORTS / "fairness_by_age.csv")
    sc.feature_table().to_csv(REPORTS / "scorecard_features.csv", index=False)
    sc.binner.iv_table().to_csv(REPORTS / "information_value.csv", header=["iv"])

    # --- Save
    joblib.dump(sc, MODELS / "scorecard.joblib")
    joblib.dump(cal, MODELS / "lightgbm_calibrated.joblib")
    np.save(MODELS / "reference_scores.npy", sc.score(Xtr))  # for PSI monitoring
    (REPORTS / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2)); print(fair.round(3))
    return res


if __name__ == "__main__":
    main()
