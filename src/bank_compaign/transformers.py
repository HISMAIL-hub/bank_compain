from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
import numpy as np
import pandas as pd

class EducationImputer(BaseEstimator, TransformerMixin):
    def __init__(self, col="education", n_neighbors=5):
        self.col = col
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = X.columns
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        self.imp_ = KNNImputer(n_neighbors=self.n_neighbors, weights="distance").fit(Xs)
        self.levels_ = np.sort(X[self.col].dropna().unique())
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_).copy()
        mask = X[self.col].isna()
        Xi = self.imp_.transform(self.scaler_.transform(X))
        Xf = pd.DataFrame(self.scaler_.inverse_transform(Xi), columns=self.columns_, index=X.index)
        snapped = Xf[self.col].apply(lambda v: self.levels_[np.abs(self.levels_ - v).argmin()])
        X.loc[mask, self.col] = snapped[mask]
        return X

NOMINAL = ["job", "marital", "contact", "poutcome"]
DROP = ["poutcome_no_previous", "contact_unknown", "marital_single",
        "day", "month", "duration", "campaign"]

def prepare(raw, feature_cols=None):
    df = raw.copy()
    unk = df["poutcome"] == "unknown"
    df.loc[unk & (df["previous"] == 0), "poutcome"] = "no_previous"
    df.loc[unk & (df["previous"] != 0), "poutcome"] = "other"
    for c in ["default", "housing", "loan"]:
        df[c] = (df[c] == "yes").astype(int)
    df["education"] = df["education"].map({"primary": 0, "secondary": 1, "tertiary": 2})
    oh = pd.get_dummies(df[NOMINAL].astype(str), dtype=int)
    df = pd.concat([df.drop(columns=NOMINAL), oh], axis=1)
    df["balance"] = np.sign(df["balance"]) * np.log1p(df["balance"].abs())
    df["pdays"] = df["pdays"].replace(-1, 999)
    df = df.drop(columns=[c for c in DROP if c in df.columns])
    if feature_cols is not None:
        df = df.reindex(columns=feature_cols, fill_value=0)
    return df
