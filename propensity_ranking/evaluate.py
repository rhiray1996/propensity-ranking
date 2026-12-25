"""Measures that match the decision: who to call in a month, when you cannot call everyone."""

import numpy as np
import pandas as pd


def order(score: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Positions from highest to lowest score. Ties are broken at random, not by file order."""
    return np.lexsort((rng.random(len(score)), -np.asarray(score)))


def sales_at(target: np.ndarray, score: np.ndarray, share: float, rng: np.random.Generator) -> int:
    calls = round(share * len(target))
    return int(np.asarray(target)[order(score, rng)[:calls]].sum())


def monthly_capture(df: pd.DataFrame, score: np.ndarray, share: float, seed: int = 0) -> float:
    """Share of all sales found when the same share of each month's list is called.

    Choosing inside each month matters. The yes rate changes a lot over time, so one pooled
    ranking can look good only because it prefers better months.
    """
    rng = np.random.default_rng(seed)
    found = 0
    for rows in df.reset_index(drop=True).groupby("period").indices.values():
        found += sales_at(df["target"].to_numpy()[rows], score[rows], share, rng)
    return found / df["target"].sum()


def curve(df: pd.DataFrame, score: np.ndarray, steps: int = 100, seed: int = 0) -> tuple[list[int], list[int]]:
    """Calls made and sales found for every whole percent of each month's list."""
    rng = np.random.default_rng(seed)
    target = df["target"].to_numpy()
    calls, sales = np.zeros(steps + 1, int), np.zeros(steps + 1, int)
    for rows in df.reset_index(drop=True).groupby("period").indices.values():
        running = np.concatenate([[0], target[rows][order(score[rows], rng)].cumsum()])
        cut = np.array([round(i / steps * len(rows)) for i in range(steps + 1)])
        calls += cut
        sales += running[cut]
    return calls.tolist(), sales.tolist()


def pooled_capture(df: pd.DataFrame, score: np.ndarray, share: float, seed: int = 0) -> float:
    return sales_at(df["target"].to_numpy(), score, share, np.random.default_rng(seed)) / df["target"].sum()


def capture_interval(df: pd.DataFrame, score: np.ndarray, share: float, repeats: int = 500, seed: int = 0) -> list[float]:
    """95% bootstrap interval, resampling customers inside each month."""
    rng = np.random.default_rng(seed)
    target = df["target"].to_numpy()
    groups = list(df.reset_index(drop=True).groupby("period").indices.values())
    values = []
    for _ in range(repeats):
        found = total = 0
        for rows in groups:
            pick = rng.choice(rows, len(rows))
            found += sales_at(target[pick], score[pick], share, rng)
            total += target[pick].sum()
        values.append(found / total)
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def psi(expected: pd.Series, actual: pd.Series, floor: float = 1e-4) -> float:
    """Population stability index: how far a feature's mix has moved since training."""
    names = sorted(set(expected.unique()) | set(actual.unique()))
    e = expected.value_counts(normalize=True).reindex(names, fill_value=0).clip(lower=floor)
    a = actual.value_counts(normalize=True).reindex(names, fill_value=0).clip(lower=floor)
    return float(((a - e) * np.log(a / e)).sum())
