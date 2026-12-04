from pathlib import Path

from calls import WORDS, load_calls, split

CALLS = Path(__file__).with_name("calls.csv")


def test_the_libraries_load():
    from tabicl import TabICLClassifier
    import torch

    assert TabICLClassifier().n_estimators == 8
    assert torch.ones(2).sum() == 2


def test_calls_load_with_their_words_as_categories():
    X, y = load_calls(CALLS)
    assert X.shape == (1000, 12)
    assert all(X[word].dtype == "category" for word in WORDS)
    assert set(y) == {0, 1} and y.sum() == 113


def test_split_keeps_the_test_calls_out():
    X, y = load_calls(CALLS)
    pool, y_pool, X_val, y_val = split(X, y, validation=200, test=100)
    assert (len(pool), len(X_val)) == (700, 200)
    assert pool.index.intersection(X_val.index).empty
