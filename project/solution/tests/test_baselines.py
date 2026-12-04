import numpy as np
from sklearn.model_selection import cross_val_score

import data
from baselines import Rule, baselines


def test_rule_says_yes_where_it_holds(table):
    X, y, _ = data.load(table.csv, table)
    chances = Rule("late_sep >= 1").fit(X, y).predict_proba(X)
    assert chances.shape == (len(X), 2)
    assert (chances[:, 1] == (X["late_sep"] >= 1)).all()
    assert np.allclose(chances.sum(axis=1), 1)


def test_rule_picks_its_rows(table):
    X, y, _ = data.load(table.csv, table)
    picked = Rule("age < 30").fit(X, y).predict(X)
    assert (picked == (X["age"] < 30)).all()


def test_rule_runs_on_folds_like_any_model(table):
    X, y, _ = data.load(table.csv, table)
    scores = cross_val_score(Rule(table.rule), X, y, cv=3, scoring="roc_auc")
    assert scores.mean() > 0.6


def test_both_baselines_are_there(table):
    assert list(baselines(table)) == ["most common answer", "rule by hand"]
