"""WoE + logistic regression scorecard with points and reason codes."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import BASE_SCORE, BASE_ODDS, PDO
from .woe import WoEBinner

FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)

REASONS = {
    "RevolvingUtilizationOfUnsecuredLines": "High utilization of revolving credit",
    "age": "Age band",
    "DebtRatio": "High debt-to-income ratio",
    "MonthlyIncome": "Low or unverified income",
    "NumberOfOpenCreditLinesAndLoans": "Number of open credit lines",
    "NumberRealEstateLoansOrLines": "Real estate loan profile",
    "NumberOfDependents": "Number of dependents",
    "TotalPastDue": "History of past-due payments",
    "NumberOfTime30-59DaysPastDueNotWorse": "Payments 30-59 days past due",
    "NumberOfTimes90DaysLate": "Payments 90+ days late",
    "NumberOfTime60-89DaysPastDueNotWorse": "Payments 60-89 days past due",
    "IncomePerDependent": "Low income per dependent",
    "DebtAmount": "High absolute debt amount",
}


class Scorecard:
    def __init__(self, C=0.5, max_bins=8):
        self.binner = WoEBinner(max_bins=max_bins)
        self.lr = LogisticRegression(C=C, max_iter=1000)

    def fit(self, X, y, iv_min=0.02):
        self.binner.fit(X, y)
        iv = self.binner.iv_table()
        self.selected_ = iv[iv >= iv_min].index.tolist()
        W = self.binner.transform(X)[self.selected_]
        self.lr.fit(W, y)
        # mean points per feature on training data, used as the reference for reason codes
        self.mean_points_ = self._points(W).mean()
        return self

    def _woe(self, X):
        return self.binner.transform(X)[self.selected_]

    def _points(self, W):
        coefs = self.lr.coef_[0]
        n = len(self.selected_)
        base = (OFFSET - FACTOR * self.lr.intercept_[0]) / n
        return pd.DataFrame(base - FACTOR * W.values * coefs, columns=self.selected_, index=W.index)

    def predict_pd(self, X):
        return self.lr.predict_proba(self._woe(X))[:, 1]

    def score(self, X):
        return self._points(self._woe(X)).sum(axis=1).values

    def reason_codes(self, X, top=4):
        pts = self._points(self._woe(X))
        gap = pts - self.mean_points_
        out = []
        for i in range(len(pts)):
            worst = gap.iloc[i].sort_values().head(top)
            out.append([REASONS.get(f, f) for f, v in worst.items() if v < 0])
        return out

    def feature_table(self):
        return pd.DataFrame({"feature": self.selected_, "coef": self.lr.coef_[0],
                             "iv": [self.binner.iv_[f] for f in self.selected_]})
