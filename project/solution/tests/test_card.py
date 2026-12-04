import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import make_pipeline

from card import by_group, pushes, score, top_inputs
from line import cost
from models import make_prep

COUNTS = ["rows", "yes", "picked", "recall", "precision", "false alarms"]


@pytest.fixture
def pipeline(piles):
    (X_train, y_train, _), _ = piles
    return make_pipeline(make_prep(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)


def test_score_counts_the_picks_at_the_models_line(piles, pipeline, table):
    (X_train, y_train, _), (X, y, _) = piles
    model = FixedThresholdClassifier(pipeline, threshold=0.3).fit(X_train, y_train)
    chances = model.predict_proba(X)[:, 1]
    picked = chances >= 0.3
    numbers = score(model, X, y, table)
    assert numbers["area under the ROC curve"] == pytest.approx(roc_auc_score(y, chances))
    assert numbers["picked"] == pytest.approx(picked.mean())
    assert numbers["precision"] == pytest.approx(precision_score(y, picked))
    assert numbers["recall"] == pytest.approx(recall_score(y, picked))
    assert numbers["cost a row"] == pytest.approx(cost(y, picked, table) / len(y))


def test_by_group_counts_each_group_on_its_own():
    y = pd.Series([1, 1, 0, 0, 1, 0])
    picked = np.array([True, False, True, False, True, False])
    group = pd.Series(["a", "a", "a", "b", "b", "b"])
    frame = by_group(y, picked, group)
    assert list(frame.index) == ["a", "b"]
    assert list(frame.loc["a", COUNTS]) == pytest.approx([3, 2 / 3, 2 / 3, 1 / 2, 1 / 2, 1])
    assert list(frame.loc["b", COUNTS]) == pytest.approx([3, 1 / 3, 1 / 3, 1, 1, 0])


def test_top_inputs_finds_what_the_model_leans_on(piles, pipeline):
    _, (X, y, _) = piles
    leans_on = top_inputs(pipeline, X, y, n=3)
    assert len(leans_on) == 3
    assert leans_on.index[0] == "late_sep"
    assert list(leans_on) == sorted(leans_on, reverse=True)


def test_pushes_add_up_to_the_rows_chance(piles, pipeline):
    (X_train, _, _), (X, _, _) = piles
    row = X[X["late_sep"] >= 1].head(1)
    push, base = pushes(pipeline, X_train.sample(100, random_state=0), row)
    assert base + push.sum() == pytest.approx(pipeline.predict_proba(row)[0, 1], abs=1e-6)
    assert push.abs().idxmax() == "late_sep"
    assert push["late_sep"] > 0
