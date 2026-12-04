import pandas as pd

import config
from baselines import Rule
from config import Table
from data import load


def my_table():
    assert isinstance(config.MY_TABLE, Table), "MY_TABLE in config.py describes your own table"
    return config.MY_TABLE


def test_my_table_is_described():
    table = my_table()
    rows = pd.read_csv(table.csv)
    assert len(rows) >= 200, "a table of 200 rows or more, so the test pile is not a handful"
    assert table.label in rows, f"{table.label} is a column of {table.csv}"
    answers = set(rows[table.label].dropna())
    assert len(answers) == 2 and table.yes in answers, f"{table.label} holds two answers, and one of them is {table.yes!r}"
    for column in (*table.kept_out, *table.groups):
        assert column in rows, f"{column} is a column of {table.csv}"


def test_my_rule_picks_some_rows_and_my_mistakes_cost_something():
    table = my_table()
    assert table.rule, "MY_TABLE has a rule by hand, such as \"late_sep >= 1\""
    X, y, _ = load(table.csv, table)
    picked = Rule(table.rule).fit(X, y).predict(X)
    assert 0 < picked.mean() < 1, f"the rule {table.rule!r} picks some rows, and not all of them"
    assert table.cost_miss > 0 and table.cost_false_alarm > 0
