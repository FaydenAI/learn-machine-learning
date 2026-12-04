import pandas as pd

import data


def test_split_keeps_a_fifth_apart(table):
    train, test = data.split_once(table)
    assert len(test) == 120 and len(train) == 480
    assert not set(train["id"]) & set(test["id"])


def test_split_keeps_the_share_of_yes_in_both_piles(table):
    train, test = data.split_once(table)
    assert abs(train["default"].mean() - test["default"].mean()) < 0.01


def test_split_is_the_same_every_time(table):
    _, first = data.split_once(table)
    _, again = data.split_once(table)
    assert list(first["id"]) == list(again["id"])


def test_split_saves_both_piles(table):
    data.split_once(table)
    train_path, test_path = data.piles(table)
    assert len(pd.read_csv(train_path)) == 480 and len(pd.read_csv(test_path)) == 120


def test_load_keeps_the_label_and_the_kept_out_columns_away_from_the_inputs(table):
    X, y, groups = data.load(table.csv, table)
    assert "default" not in X
    assert not set(table.kept_out) & set(X.columns)
    assert "age" in X and "late_sep" in X


def test_load_makes_the_label_one_for_yes(table):
    X, y, groups = data.load(table.csv, table)
    rows = pd.read_csv(table.csv)
    assert sorted(y.unique()) == [0, 1]
    assert (y == (rows["default"] == 1)).all()


def test_load_gives_the_groups(table):
    X, y, groups = data.load(table.csv, table)
    assert list(groups.columns) == ["sex", "age_band"]
    assert len(groups) == len(X)
