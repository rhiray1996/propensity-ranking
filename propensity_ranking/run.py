"""Step 2. Run the final test once and save every number the website shows."""

import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from .data import load
from .evaluate import capture_interval, curve, monthly_capture, pooled_capture, psi
from .models import CANDIDATES, CHOSEN, KNOWN_TOO_LATE, features, logistic, scores
from .select import SHARE, TEST_START, rolling_scores, select

OUT = Path(__file__).parents[1] / "results" / "results.json"


def leaked_scores(df, months) -> np.ndarray:
    """What the scores would be with columns that are only known after the calls."""
    parts = []
    for month in months:
        train, now = df[df["period"] < month], df[df["period"] == month]
        model = logistic(extra=KNOWN_TOO_LATE).fit(features(train, KNOWN_TOO_LATE), train["target"])
        parts.append(scores(model, features(now, KNOWN_TOO_LATE)))
    return np.concatenate(parts)


def frozen_scores(old, test) -> np.ndarray:
    """A model trained once on 2008 and never updated."""
    return scores(CANDIDATES[CHOSEN]().fit(features(old), old["target"]), features(test))


def main() -> dict:
    df = load()
    early, test = df[df["period"] < TEST_START], df[df["period"] >= TEST_START]
    months = sorted(test["period"].unique())
    build = CANDIDATES[CHOSEN]

    old = df[df["period"] < "2009"]

    # These do not depend on each other, so they run at the same time.
    retrained, rule, with_economy, leaked, frozen, selection = Parallel(n_jobs=4)(
        [
            delayed(rolling_scores)(df, build, months),
            delayed(rolling_scores)(df, CANDIDATES["Past buyers first (rule)"], months),
            delayed(rolling_scores)(df, CANDIDATES["Logistic regression with economy"], months),
            delayed(leaked_scores)(df, months),
            delayed(frozen_scores)(old, test),
            delayed(select)(early),
        ]
    )

    options = {"retrained": retrained, "frozen": frozen, "rule": rule}
    curves = {name: curve(test, s) for name, s in options.items()}
    intervals = Parallel(n_jobs=3)(delayed(capture_interval)(test, s, SHARE) for s in options.values())
    summary = {
        name: {"found": monthly_capture(test, s, SHARE), "interval": interval}
        for (name, s), interval in zip(options.items(), intervals)
    }

    monthly = []
    for month in months:
        here = (test["period"] == month).to_numpy()
        rows = test[here]
        monthly.append(
            {
                "month": month,
                "customers": int(here.sum()),
                "actual": float(rows["target"].mean()),
                "retrained": float(retrained[here].mean()),
                "frozen": float(frozen[here].mean()),
                "psi_past_result": psi(old["poutcome"], rows["poutcome"]),
                "psi_job": psi(old["job"], rows["job"]),
            }
        )

    result = {
        "share": SHARE,
        "customers": len(test),
        "sales": int(test["target"].sum()),
        "months": len(months),
        "period": [months[0], months[-1]],
        "selection": selection,
        "chosen": CHOSEN,
        "summary": summary,
        "calls": curves["retrained"][0],
        "sales_found": {name: c[1] for name, c in curves.items()},
        "monthly": monthly,
        "traps": {
            "leaked_within_month": monthly_capture(test, leaked, SHARE),
            "economy_pooled": pooled_capture(test, with_economy, SHARE),
            "economy_within_month": monthly_capture(test, with_economy, SHARE),
            "chosen_pooled": pooled_capture(test, retrained, SHARE),
        },
    }
    result = json.loads(json.dumps(result), parse_float=lambda v: round(float(v), 4))
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("customers", "sales", "months", "summary", "traps")}, indent=1))
    for m in r["monthly"]:
        print(m)
    print({k: [v[i] for i in (10, 20, 30, 50, 80)] for k, v in r["sales_found"].items()}, [r["calls"][i] for i in (10, 20, 30, 50, 80)])
