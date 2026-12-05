import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import data
from models import candidates, make_prep, pick, race


def test_prep_turns_each_word_into_a_column(table):
    X, y, _ = data.load(table.csv, table)
    prepared = make_prep().fit(X).transform(X)
    words = X["education"].nunique() + X["marriage"].nunique()
    numbers = X.select_dtypes("number").shape[1]
    assert prepared.shape == (len(X), words + numbers)


def test_prep_keeps_the_columns_own_names(table):
    X, y, _ = data.load(table.csv, table)
    names = list(make_prep().fit(X).get_feature_names_out())
    assert "late_sep" in names and "education_university" in names


def test_prep_puts_the_numbers_on_one_ruler(table):
    X, y, _ = data.load(table.csv, table)
    prep = make_prep().fit(X)
    prepared = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    assert np.isclose(prepared["credit_limit"].mean(), 0) and np.isclose(prepared["credit_limit"].std(ddof=0), 1)


def test_prep_takes_a_word_it_never_saw(table):
    X, y, _ = data.load(table.csv, table)
    prep = make_prep().fit(X)
    stranger = X.head(1).assign(education="unknown")
    words = prep.transform(stranger)[:, :X["education"].nunique()]
    assert not words.any()


def test_prep_fills_an_empty_number_and_flags_it(table):
    X, y, _ = data.load(table.csv, table)
    X.loc[X.index[:10], "credit_limit"] = np.nan
    prep = make_prep().fit(X)
    prepared = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    assert not prepared.isna().any().any()
    assert prepared["missingindicator_credit_limit"].sum() == 10


def test_prep_takes_an_empty_cell_behind_a_model(table):
    X, y, _ = data.load(table.csv, table)
    X.loc[X.index[:10], "credit_limit"] = np.nan
    X.loc[X.index[10:20], "education"] = np.nan
    make_pipeline(make_prep(), LogisticRegression(max_iter=1000)).fit(X, y)


def test_prep_works_behind_every_candidate(table):
    X, y, _ = data.load(table.csv, table)
    for name, model in candidates().items():
        assert model.fit(X, y).score(X, y) > 0.7, name


def test_race_scores_every_model_on_five_folds(table):
    X, y, _ = data.load(table.csv, table)
    models = {"most common": DummyClassifier(), "logistic": make_pipeline(make_prep(), LogisticRegression())}
    board = race(models, X, y)
    assert list(board.index) == ["most common", "logistic"]
    assert list(board.columns) == ["average", "spread"]
    assert board.loc["most common", "average"] == 0.5
    assert 0.7 < board.loc["logistic", "average"] < 1
    assert 0 < board.loc["logistic", "spread"] < 0.1


def test_race_uses_the_same_folds_each_time(table):
    X, y, _ = data.load(table.csv, table)
    models = {"logistic": make_pipeline(make_prep(), LogisticRegression())}
    assert race(models, X, y).equals(race(models, X, y))


def board(*rows):
    return pd.DataFrame(rows, columns=["model", "average", "spread"]).set_index("model")


def test_pick_takes_the_best_when_it_is_clearly_ahead():
    assert pick(board(("rule", 0.68, 0.01), ("simple", 0.72, 0.01), ("trees", 0.78, 0.01))) == "trees"


def test_pick_gives_a_tie_to_the_simpler_model():
    assert pick(board(("rule", 0.68, 0.01), ("simple", 0.775, 0.01), ("trees", 0.78, 0.01))) == "simple"


def test_pick_reads_the_spread_of_the_best_model():
    assert pick(board(("simple", 0.70, 0.08), ("trees", 0.78, 0.01))) == "trees"
    assert pick(board(("simple", 0.70, 0.01), ("trees", 0.78, 0.09))) == "simple"
