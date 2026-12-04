import numpy as np

from config import Table
from line import cheapest_line, cost

FIVE_TO_ONE = Table(name="t", csv="t.csv", about="", label="y", yes=1, rule="", cost_miss=5, cost_false_alarm=1)
ONE_TO_ONE = Table(name="t", csv="t.csv", about="", label="y", yes=1, rule="", cost_miss=1, cost_false_alarm=1)


def test_cost_counts_each_miss_and_each_needless_pick():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    picked = np.array([True, False, False, True, True, False, False])
    assert cost(y, picked, FIVE_TO_ONE) == 2 * 5 + 2 * 1
    assert cost(y, picked, ONE_TO_ONE) == 4


def test_cost_of_picking_no_one_is_every_yes_missed():
    y = np.array([1, 0, 1, 0, 0])
    assert cost(y, np.zeros(5, dtype=bool), FIVE_TO_ONE) == 10


def test_cheapest_line_is_the_lowest_cost_of_every_line():
    rng = np.random.default_rng(0)
    chances = rng.random(2000)
    y = (rng.random(2000) < chances).astype(int)
    line = cheapest_line(y, chances, FIVE_TO_ONE)
    every = {round(other, 2): cost(y, chances >= other, FIVE_TO_ONE) for other in np.arange(1, 100) / 100}
    assert cost(y, chances >= line, FIVE_TO_ONE) == min(every.values())
    assert 0.01 <= line <= 0.99


def test_a_costly_miss_lowers_the_line():
    rng = np.random.default_rng(1)
    chances = rng.random(5000)
    y = (rng.random(5000) < chances).astype(int)
    assert abs(cheapest_line(y, chances, ONE_TO_ONE) - 0.5) < 0.06
    assert abs(cheapest_line(y, chances, FIVE_TO_ONE) - 1 / 6) < 0.06
