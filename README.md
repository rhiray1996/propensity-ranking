# Propensity ranking

[![tests](https://github.com/rhiray1996/propensity-ranking/actions/workflows/tests.yml/badge.svg)](https://github.com/rhiray1996/propensity-ranking/actions/workflows/tests.yml)

Who should a bank phone first when it cannot phone everyone? This project ranks customers from a
public dataset and measures how many sales each way of choosing would have found.

**[Try it in your browser](https://rushikeshhiray.com/projects/propensity-ranking)**

This is a personal project on public data. It uses no data or code from any employer.

## Main result

A model retrained every month found 655 sales, against 574 for the same model trained once. A simple
rule with no model, calling past buyers first, found 642. The model's lead over that rule could be
chance.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/chart-dark.svg">
  <img src="docs/chart-light.svg" width="640" alt="Bar chart. Sales found from the same 993 calls: random 442, model trained once 574, past buyers first with no model 642, model retrained monthly 655.">
</picture>

## Results

Sales found when 20% of each month's customers are called (993 calls, 2,209 possible sales):

| Way of choosing | Sales found | Share |
|---|---|---|
| Random (expected) | 442 | 20.0% |
| Logistic regression, trained once on 2008 | 574 | 26.0% |
| Past buyers first, no model | 642 | 29.1% |
| Logistic regression, retrained monthly | 655 | 29.7% |

The model's lead over the simple rule at 20% could be chance (95% interval: -7 to 40 sales). At 50%
it is 64 sales (30 to 107). The model's forecasts are far too low in every test month, so use it to
rank customers and not to predict sales totals.

## Choices

- Each month is scored by a model trained only on earlier months.
- Customers are ranked within a month, so a model gets no credit for spotting good months.
- `duration` and `campaign` are left out. They are known only after the calls.
- `month` is left out as an input. It is used only to put rows in time order.

## Run it

Tested with Python 3.14.

```
pip install -r requirements.txt
python -m pytest -q
python -m propensity_ranking.select    # step 1: choose a model, using calls up to May 2009
python -m propensity_ranking.run       # step 2: final test, June 2009 to November 2010
python -m propensity_ranking.compare   # step 3: could the difference be chance?
```

The first run downloads about 1 MB from the UCI Machine Learning Repository and checks that it is
the exact file these results came from. Results are saved in `results/results.json`. Run step 3
after step 2, because step 2 rewrites that file.

## Files

| File | What it does |
|---|---|
| `propensity_ranking/data.py` | Downloads the data, checks it and rebuilds the year of each row |
| `propensity_ranking/models.py` | Features, candidate models and the no-model rule |
| `propensity_ranking/evaluate.py` | Sales found, bootstrap intervals and drift (PSI) |
| `propensity_ranking/select.py` | Step 1: model choice on early months |
| `propensity_ranking/run.py` | Step 2: final test on later months |
| `propensity_ranking/compare.py` | Step 3: intervals for the differences |

## Limits

- The data covers only people the bank chose to call.
- It is one product at one bank during a financial crisis, so the results may not hold elsewhere.
- The model uses age, job and marital status. Real use would need a fairness and legal review.
- The file names only the month of each call. The year is worked out from the order of the rows.

## Data

Moro, S., Rita, P. and Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository.
https://doi.org/10.24432/C5K306. License: CC BY 4.0.

The code is under the MIT License. The data is not included and keeps its own license.
