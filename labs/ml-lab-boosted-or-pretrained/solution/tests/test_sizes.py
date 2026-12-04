from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier

from calls import load_calls, split
from sizes import race_sizes

CALLS = Path(__file__).with_name("calls.csv")


def few_trees():
    return HistGradientBoostingClassifier(max_iter=10, random_state=0)


def test_one_row_for_each_size_and_each_model():
    pool, y_pool, X_val, y_val = split(*load_calls(CALLS), validation=200, test=100)
    rows = race_sizes([200, 400], {"a": few_trees, "b": few_trees}, pool, y_pool, X_val, y_val)
    assert [(row["size"], row["model"]) for row in rows] == [(200, "a"), (200, "b"), (400, "a"), (400, "b")]
    assert all(set(row) == {"size", "model", "score", "fit", "predict"} for row in rows)
    assert all(0 <= row["score"] <= 1 and row["fit"] >= 0 and row["predict"] >= 0 for row in rows)


def test_each_size_learns_from_its_own_table():
    pool, y_pool, X_val, y_val = split(*load_calls(CALLS), validation=200, test=100)
    rows = race_sizes([200, 400], {"a": few_trees}, pool, y_pool, X_val, y_val)
    assert rows[0]["score"] != rows[1]["score"]
