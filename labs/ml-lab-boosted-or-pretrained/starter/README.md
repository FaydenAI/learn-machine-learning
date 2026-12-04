# Boosted trees or a pretrained model?

A lab of the Machine Learning course on [faydenai.com](https://faydenai.com/learn/machine-learning/ml-lab-boosted-or-pretrained):
boosted trees that stop early against a thousand trees that never stop, then TabICL, a pretrained table model, raced
against boosted trees tuned on folds, on tables of a bank's calls of three sizes.

This folder is where you build the lab, one step at a time: `GUIDE.md` has the steps. `solution/`, beside it, is
the finished lab, to read when you are stuck or to compare with after.

## Set up

```bash
uv sync
uv run python fetch.py
```

`fetch.py` downloads the bank's calls from UCI once, into `data/`.

## Run

```bash
uv run python boosted.py
uv run python race.py 1000
uv run python race.py 1000 --leak
uv run python sizes.py
```

`boosted.py` grows boosted trees on 5,000 calls, stopped early and never stopped. `race.py` races TabICL against
tuned trees on one table, and `--leak` puts the validation calls into that table too. `sizes.py` races them at 1,000,
5,000 and 10,000 calls, which takes a few minutes. Each prints its scores, the area under the ROC curve, and the
seconds each model took.

## Test

```bash
uv run pytest
```

The tests read `tests/calls.csv`, 1,000 of the calls, so they need no internet.

## The data and the model

Bank Marketing, dataset 222 of the UCI Machine Learning Repository, CC BY 4.0: S. Moro, P. Cortez and P. Rita, "A
Data-Driven Approach to Predict the Success of Bank Telemarketing", *Decision Support Systems* 62 (2014), 22-31.

TabICL is BSD-3-Clause. The first time it runs, it downloads its weights, about 210 MB, from the Hugging Face Hub,
with no account.
