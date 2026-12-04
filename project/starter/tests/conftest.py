import numpy as np
import pandas as pd
import pytest

import data
from config import Table

MONTHS = ["sep", "aug", "jul", "jun", "may", "apr"]


def fake_clients(n=600, seed=0):
    """A small table shaped like the clients, where being late in September makes a default likely."""
    rng = np.random.default_rng(seed)
    clients = pd.DataFrame({
        "id": np.arange(1, n + 1),
        "credit_limit": rng.choice([20_000, 50_000, 100_000, 200_000, 500_000], n),
        "sex": rng.choice(["male", "female"], n),
        "education": rng.choice(["graduate school", "university", "high school"], n),
        "marriage": rng.choice(["married", "single"], n),
        "age": rng.integers(21, 70, n),
    })
    for month in MONTHS:
        clients[f"late_{month}"] = rng.choice([-1, 0, 1, 2], n, p=[0.4, 0.35, 0.15, 0.1])
        clients[f"bill_{month}"] = rng.integers(0, 100_000, n)
    chance = np.where(clients["late_sep"] >= 1, 0.7, 0.1)
    clients["default"] = (rng.random(n) < chance).astype(int)
    clients["age_band"] = np.where(clients["age"] < 40, "under 40", "40 and over")
    return clients


@pytest.fixture
def table(tmp_path, monkeypatch):
    """The fake clients as a table, its files in a folder of their own."""
    monkeypatch.setattr(data, "DATA", tmp_path)
    csv = tmp_path / "fake.csv"
    fake_clients().to_csv(csv, index=False)
    return Table(name="fake", csv=csv, about="Fake clients for the tests.", label="default", yes=1,
                 rule="late_sep >= 1", cost_miss=5, cost_false_alarm=1,
                 kept_out=("id", "sex", "age_band"), groups=("sex", "age_band"))


@pytest.fixture
def piles(table):
    """The fake clients, split once: the inputs, the label and the groups of each pile."""
    data.split_once(table)
    train_path, test_path = data.piles(table)
    return data.load(train_path, table), data.load(test_path, table)
