from dataclasses import dataclass
from pathlib import Path

SEED = 0

DATA = Path("data")
MODELS = Path("models")
REPORTS = Path("reports")


@dataclass(frozen=True)
class Table:
    """A table the build can learn from: one row a case, and one column that says yes or no."""

    name: str
    csv: Path
    about: str
    label: str
    yes: object
    rule: str = ""
    cost_miss: float = 1
    cost_false_alarm: float = 1
    kept_out: tuple = ()
    groups: tuple = ()


CLIENTS = Table(
    name="clients",
    csv=DATA / "clients.csv",
    about="30,000 credit card clients of a bank in Taiwan, April to September 2005 (UCI, CC BY 4.0).",
    label="default",
    yes=1,
    rule="late_sep >= 1",
    # A choice, not a fact of the data: a missed default costs the bank as much as five needless calls.
    cost_miss=5,
    cost_false_alarm=1,
    # The id only names a row. The model is never shown sex; the card checks its scores by sex anyway.
    kept_out=("id", "sex", "age_band"),
    groups=("sex", "age_band"),
)

MY_TABLE = Table(
    name="mine",
    csv=Path("my_table.csv"),
    about="1,000 credits of a bank in southern Germany, 1973 to 1975, bad credits oversampled (UCI, CC BY 4.0).",
    label="credit_risk",
    yes="bad",
    rule="status == 'below 0 DM'",
    # The data's own page gives these costs: a bad credit taken for good costs five times the other mistake.
    cost_miss=5,
    cost_false_alarm=1,
    kept_out=("personal_status_sex", "foreign_worker", "age_band"),
    groups=("age_band",),
)

TABLES = {table.name: table for table in (CLIENTS, MY_TABLE) if table is not None}
