import pandas as pd
import pytest

from conftest import fake_clients
from look import check, first_look


def test_looked_a_clean_table_passes():
    check(fake_clients(), "default")


def test_looked_a_file_read_as_one_column_stops(tmp_path):
    csv = tmp_path / "semicolons.csv"
    fake_clients().to_csv(csv, sep=";", index=False)
    with pytest.raises(AssertionError, match="separator"):
        check(pd.read_csv(csv), "default")


def test_looked_rows_that_repeat_stop():
    clients = fake_clients()
    with pytest.raises(AssertionError, match="repeat"):
        check(pd.concat([clients, clients.head(1)]), "default")


def test_looked_a_row_with_no_label_stops():
    clients = fake_clients().astype({"default": float})
    clients.loc[0, "default"] = None
    with pytest.raises(AssertionError, match="label"):
        check(clients, "default")


def test_looked_the_first_look_counts_the_copies_and_the_gaps(capsys):
    clients = fake_clients().astype({"age": float})
    clients.loc[:2, "age"] = None
    first_look(pd.concat([clients, clients.tail(2)]), "default")
    printed = capsys.readouterr().out
    assert "rows that repeat: 2" in printed
    assert "'age': 3" in printed
