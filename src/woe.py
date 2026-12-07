"""Weight-of-Evidence binning transformer (sklearn compatible). NaN gets its own bin."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class WoEBinner(BaseEstimator, TransformerMixin):
    def __init__(self, max_bins=8, min_bin_frac=0.03, features=None):
        self.max_bins = max_bins
        self.min_bin_frac = min_bin_frac
        self.features = features

    def _edges(self, s: pd.Series):
        s = s.dropna()
        uniq = s.nunique()
        if uniq <= 1:
            return np.array([])
        if uniq <= self.max_bins:
            v = np.sort(s.unique())
            return (v[:-1] + v[1:]) / 2
        q = np.unique(s.quantile(np.linspace(0, 1, self.max_bins + 1)[1:-1]).values)
        return q

    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = pd.Series(np.asarray(y)).reset_index(drop=True)
        self.features_ = list(self.features or X.columns)
        tot_bad, tot_good = y.sum(), (1 - y).sum()
        self.edges_, self.woe_, self.iv_ = {}, {}, {}
        for f in self.features_:
            edges = self._edges(X[f])
            b = self._bin(X[f], edges)
            df = pd.DataFrame({"b": b, "y": y})
            g = df.groupby("b")["y"].agg(["sum", "count"])
            bad = g["sum"] + 0.5
            good = g["count"] - g["sum"] + 0.5
            woe = np.log((good / (tot_good + 0.5)) / (bad / (tot_bad + 0.5)))
            self.edges_[f] = edges
            self.woe_[f] = woe.to_dict()
            iv = ((good / (tot_good + 0.5)) - (bad / (tot_bad + 0.5))) * woe
            self.iv_[f] = float(iv.sum())
        return self

    @staticmethod
    def _bin(s, edges):
        idx = np.searchsorted(edges, s.values, side="right").astype(float)
        idx[s.isna().values] = -1  # missing bin
        return idx

    def transform(self, X):
        X = pd.DataFrame(X).reset_index(drop=True)
        out = pd.DataFrame(index=X.index)
        for f in self.features_:
            b = self._bin(X[f], self.edges_[f])
            m = self.woe_[f]
            out[f] = [m.get(v, 0.0) for v in b]  # unseen bin -> neutral
        return out

    def iv_table(self):
        return pd.Series(self.iv_).sort_values(ascending=False)
