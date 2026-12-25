"""Step 3. Is one way of choosing really better than another, or could it be chance?

Both ways are scored on the same resampled customers, so the interval is for the difference itself.
"""

import json

import numpy as np
from joblib import Parallel, delayed

from .data import load
from .evaluate import sales_at
from .models import CANDIDATES, CHOSEN
from .run import OUT, frozen_scores
from .select import TEST_START, rolling_scores


def difference(test, a, b, share: float, repeats: int = 1000, seed: int = 0) -> dict:
    """Extra sales from a over b, with a 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    target = test["target"].to_numpy()
    groups = list(test.reset_index(drop=True).groupby("period").indices.values())
    values = []
    for _ in range(repeats):
        extra = 0
        for rows in groups:
            pick = rng.choice(rows, len(rows))
            extra += sales_at(target[pick], a[pick], share, rng) - sales_at(target[pick], b[pick], share, rng)
        values.append(extra)
    low, high = np.percentile(values, [2.5, 97.5])
    return {"share": share, "low": round(float(low)), "high": round(float(high))}


def main() -> dict:
    df = load()
    test = df[df["period"] >= TEST_START]
    months = sorted(test["period"].unique())
    old = df[df["period"] < "2009"]
    model, rule, frozen = Parallel(n_jobs=3)(
        [
            delayed(rolling_scores)(df, CANDIDATES[CHOSEN], months),
            delayed(rolling_scores)(df, CANDIDATES["Past buyers first (rule)"], months),
            delayed(frozen_scores)(old, test),
        ]
    )
    jobs = [("model_vs_rule", rule, 0.2), ("model_vs_rule", rule, 0.5), ("model_vs_frozen", frozen, 0.2)]
    found = Parallel(n_jobs=3)(delayed(difference)(test, model, other, share) for _, other, share in jobs)
    result = json.loads(OUT.read_text(encoding="utf-8"))
    result["differences"] = [{"name": name, **row} for (name, _, _), row in zip(jobs, found)]
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result["differences"]


if __name__ == "__main__":
    for row in main():
        print(row)
