from pathlib import Path

from boosted import boosted
from calls import load_calls

CALLS = Path(__file__).with_name("calls.csv")


def test_boosted_trees_may_grow_a_thousand_trees():
    for stop in (True, False):
        settings = boosted(stop).get_params()
        assert settings["max_iter"] == 1000
        assert settings["early_stopping"] is stop
        assert settings["random_state"] == 0


def test_stopped_early_they_keep_far_fewer():
    X, y = load_calls(CALLS)
    model = boosted(True).fit(X, y)
    assert model.n_iter_ < 100
