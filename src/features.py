"""Stateless cleaning + feature engineering. Same code runs in training and serving."""
import numpy as np
import pandas as pd

from .config import RAW_FEATURES

DELINQ = ["NumberOfTime30-59DaysPastDueNotWorse",
          "NumberOfTimes90DaysLate",
          "NumberOfTime60-89DaysPastDueNotWorse"]

FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines", "age", "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", "NumberRealEstateLoansOrLines",
    "NumberOfDependents", "TotalPastDue", "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate", "NumberOfTime60-89DaysPastDueNotWorse",
    "IncomePerDependent", "DebtAmount",
]


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    X = df[RAW_FEATURES].copy()
    # 96/98 are known placeholder codes in the delinquency columns -> treat as missing, then cap
    for c in DELINQ:
        X[c] = X[c].where(~X[c].isin([96, 98]), np.nan).clip(upper=10)
    X["RevolvingUtilizationOfUnsecuredLines"] = X["RevolvingUtilizationOfUnsecuredLines"].clip(upper=2)
    # DebtRatio is a ratio, but when income is missing it holds an absolute amount; cap it
    X["DebtRatio"] = X["DebtRatio"].clip(upper=5)
    X["MonthlyIncome"] = X["MonthlyIncome"].clip(upper=50_000)
    X["NumberOfOpenCreditLinesAndLoans"] = X["NumberOfOpenCreditLinesAndLoans"].clip(upper=30)
    X["NumberRealEstateLoansOrLines"] = X["NumberRealEstateLoansOrLines"].clip(upper=10)
    X["NumberOfDependents"] = X["NumberOfDependents"].clip(upper=8)
    X.loc[(X["age"] < 18) | (X["age"] > 100), "age"] = np.nan
    # Engineered
    X["TotalPastDue"] = X[DELINQ].sum(axis=1, min_count=1)
    X["IncomePerDependent"] = X["MonthlyIncome"] / (1 + X["NumberOfDependents"].fillna(0))
    X["DebtAmount"] = X["DebtRatio"] * X["MonthlyIncome"]
    return X[FEATURES]
