import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.features import clean_and_engineer, FEATURES
from src.metrics import psi
from src.predict import predict_one
from api.main import app

GOOD = {"RevolvingUtilizationOfUnsecuredLines": 0.05, "age": 55, "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.2, "MonthlyIncome": 9000, "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 1}
BAD = {**GOOD, "RevolvingUtilizationOfUnsecuredLines": 1.4, "age": 24, "NumberOfTimes90DaysLate": 4,
       "NumberOfTime30-59DaysPastDueNotWorse": 3, "MonthlyIncome": 1200, "DebtRatio": 2.5}


def test_features_handle_placeholder_codes():
    df = pd.DataFrame([{**GOOD, "NumberOfTimes90DaysLate": 98}])
    X = clean_and_engineer(df)
    assert list(X.columns) == FEATURES and X["NumberOfTimes90DaysLate"].isna().all()


def test_good_scores_higher_than_bad():
    g, b = predict_one(GOOD), predict_one(BAD)
    assert g["score"] > b["score"] and g["probability_of_default"] < b["probability_of_default"]
    assert g["decision"] == "approve" and b["decision"] == "decline" and b["reasons"]


def test_missing_income_ok():
    assert "score" in predict_one({**GOOD, "MonthlyIncome": None, "NumberOfDependents": None})


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6


def test_api():
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/predict", json=GOOD)
    assert r.status_code == 200 and r.json()["decision"] == "approve"
    assert c.post("/predict", json={**GOOD, "age": 5}).status_code == 422
