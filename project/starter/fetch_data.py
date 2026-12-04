"""Download the credit card clients from UCI and save them, with names for their columns, as data/clients.csv."""
import pandas as pd

from config import CLIENTS, DATA

SOURCE = "https://archive.ics.uci.edu/static/public/350/data.csv"
MONTHS = ["sep", "aug", "jul", "jun", "may", "apr"]

# The file calls its columns X1 to X23 and Y. The data's page says what each one holds.
NAMES = {"ID": "id", "X1": "credit_limit", "X2": "sex", "X3": "education", "X4": "marriage", "X5": "age", "Y": "default"}
NAMES |= {f"X{6 + n}": f"late_{month}" for n, month in enumerate(MONTHS)}
NAMES |= {f"X{12 + n}": f"bill_{month}" for n, month in enumerate(MONTHS)}
NAMES |= {f"X{18 + n}": f"paid_{month}" for n, month in enumerate(MONTHS)}

SEX = {1: "male", 2: "female"}
EDUCATION = {1: "graduate school", 2: "university", 3: "high school", 4: "other"}
MARRIAGE = {1: "married", 2: "single", 3: "other"}


def main():
    clients = pd.read_csv(SOURCE).rename(columns=NAMES)
    clients["sex"] = clients["sex"].map(SEX)
    # The page lists four codes for education and three for marriage. A few hundred rows hold others.
    clients["education"] = clients["education"].map(EDUCATION).fillna("unknown")
    clients["marriage"] = clients["marriage"].map(MARRIAGE).fillna("unknown")
    clients["age_band"] = pd.cut(clients["age"], [0, 30, 40, 50, 200], right=False,
                                 labels=["18 to 29", "30 to 39", "40 to 49", "50 and over"])
    DATA.mkdir(exist_ok=True)
    clients.to_csv(CLIENTS.csv, index=False)
    print(f"{len(clients):,} clients, {clients.shape[1]} columns, saved to {CLIENTS.csv}")
    print(f"missed October's payment: {clients['default'].mean():.1%}")


if __name__ == "__main__":
    main()
