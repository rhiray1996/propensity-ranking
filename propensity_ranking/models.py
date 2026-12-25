"""Features and candidate models."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 7

# Not used, because the value is only known once the calls are over:
#   duration  length of the last call
#   campaign  how many calls it took, including the last one
KNOWN_TOO_LATE = ["duration", "campaign"]

CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "day_of_week", "poutcome"]
NUMERIC = ["age", "previous", "contacted_before", "days_since_contact"]
ECONOMY = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def features(df: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    """999 in pdays means "never contacted", so split it into a flag and a number."""
    contacted = df["pdays"] != 999
    return df.assign(
        contacted_before=contacted.astype(int),
        days_since_contact=df["pdays"].where(contacted, 0),
    )[CATEGORICAL + NUMERIC + ECONOMY + (extra or [])]


def _columns(numeric: list[str], dense: bool):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    return make_column_transformer((encoder, CATEGORICAL), (StandardScaler(), numeric))


def logistic(economy: bool = False, extra: list[str] | None = None):
    numeric = NUMERIC + (ECONOMY if economy else []) + (extra or [])
    return make_pipeline(_columns(numeric, dense=False), LogisticRegression(C=0.1, max_iter=2000))


def boosting(economy: bool = False):
    numeric = NUMERIC + (ECONOMY if economy else [])
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0, random_state=SEED
    )
    return make_pipeline(_columns(numeric, dense=True), model)


class PastBuyersFirst:
    """The rule a manager could use with no model: call people who bought last time."""

    def fit(self, x: pd.DataFrame, y) -> "PastBuyersFirst":
        return self

    def score(self, x: pd.DataFrame):
        return x["poutcome"].map({"success": 2, "failure": 1}).fillna(0).to_numpy(float)


CANDIDATES = {
    "Past buyers first (rule)": PastBuyersFirst,
    "Logistic regression": logistic,
    "Logistic regression with economy": lambda: logistic(True),
    "Gradient boosting": boosting,
    "Gradient boosting with economy": lambda: boosting(True),
}


CHOSEN = "Logistic regression"


def scores(model, x: pd.DataFrame):
    return model.score(x) if isinstance(model, PastBuyersFirst) else model.predict_proba(x)[:, 1]
