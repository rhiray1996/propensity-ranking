"""Step 1. Choose a model using calls up to May 2009. Later calls are not looked at here.

The first plan was to choose on 2008 alone. In 2008 no candidate clearly beat random calling, so there was
nothing to choose between. The selection period was extended to May 2009 before the final test
period (June 2009 to November 2010) was opened.
"""

import numpy as np

from .data import load
from .evaluate import monthly_capture
from .models import CANDIDATES, features, scores

FOLDS = ["2008-07", "2008-08", "2008-11", "2009-03", "2009-04", "2009-05"]  # skips months with under 100 calls
TEST_START = "2009-06"
SHARE = 0.2


def rolling_scores(df, build, months) -> np.ndarray:
    """For each month, train on every earlier month, then score that month."""
    parts = []
    for month in months:
        train, test = df[df["period"] < month], df[df["period"] == month]
        parts.append(scores(build().fit(features(train), train["target"]), features(test)))
    return np.concatenate(parts)


def select(df) -> list[dict]:
    if df["period"].max() >= TEST_START:
        raise ValueError("Selection must not see the test period")
    rows = []
    for name, build in CANDIDATES.items():
        by_month = {}
        for month in FOLDS:
            by_month[month] = rolling_scores(df, build, [month])
        held = df[df["period"].isin(FOLDS)]
        overall = monthly_capture(held, np.concatenate(list(by_month.values())), SHARE)
        year = {
            y: monthly_capture(
                held[held["period"].str.startswith(y)],
                np.concatenate([s for m, s in by_month.items() if m.startswith(y)]),
                SHARE,
            )
            for y in ("2008", "2009")
        }
        rows.append({"name": name, "all": overall, **year})
    return rows


if __name__ == "__main__":
    data = load()
    print(f"{'Sales found with 20% of calls':<36}  all   2008   2009")
    for row in select(data[data["period"] < TEST_START]):
        print(f"{row['name']:<36}{row['all']:.3f}  {row['2008']:.3f}  {row['2009']:.3f}")
