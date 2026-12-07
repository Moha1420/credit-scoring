import joblib
import pandas as pd

from .config import MODELS, CUTOFF_SCORE, RAW_FEATURES
from .features import clean_and_engineer

_model = None


def load():
    global _model
    if _model is None:
        _model = joblib.load(MODELS / "scorecard.joblib")
    return _model


def predict_one(applicant: dict) -> dict:
    df = pd.DataFrame([applicant])[RAW_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    X = clean_and_engineer(df)
    m = load()
    score = float(m.score(X)[0])
    pd_ = float(m.predict_pd(X)[0])
    approved = score >= CUTOFF_SCORE
    return {"probability_of_default": round(pd_, 4), "score": round(score),
            "decision": "approve" if approved else "decline",
            "reasons": [] if approved else m.reason_codes(X)[0]}
