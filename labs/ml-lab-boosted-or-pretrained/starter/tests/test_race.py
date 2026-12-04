import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from calls import auc, load_calls, split
from race import race

CALLS = Path(__file__).with_name("calls.csv")


class SlowToAnswer:
    """A stand-in model: it only keeps the rows at fit, and takes a fifth of a second to predict."""

    def fit(self, X, y):
        self.rows = len(X)
        return self

    def predict_proba(self, X):
        time.sleep(0.2)
        older = (X["age"].to_numpy() / 100).clip(0, 1)
        return np.column_stack([1 - older, older])


def test_race_times_fit_and_predict_apart():
    X, y = load_calls(CALLS)
    pool, y_pool, X_val, y_val = split(X, y, validation=200, test=100)
    score, fit_seconds, predict_seconds = race(SlowToAnswer(), pool, y_pool, X_val, y_val)
    assert 0 <= score <= 1
    assert fit_seconds < 0.1
    assert predict_seconds >= 0.2


def test_race_scores_on_the_validation_calls():
    X, y = load_calls(CALLS)
    pool, y_pool, X_val, y_val = split(X, y, validation=200, test=100)
    model = HistGradientBoostingClassifier(max_iter=20, random_state=0)
    score, _, _ = race(model, pool, y_pool, X_val, y_val)
    assert score == auc(model, X_val, y_val)
