"""Make my_table.csv: the South German Credit data from UCI, its codes written as words from its code table."""
import io
import urllib.request
import zipfile

import pandas as pd

from config import MY_TABLE

SOURCE = "https://archive.ics.uci.edu/static/public/573/south+german+credit+update.zip"

# The file's columns have German names; the data's page gives each an English one.
NAMES = {"laufkont": "status", "laufzeit": "duration", "moral": "credit_history", "verw": "purpose", "hoehe": "amount",
         "sparkont": "savings", "beszeit": "employment_duration", "rate": "installment_rate",
         "famges": "personal_status_sex", "buerge": "other_debtors", "wohnzeit": "present_residence", "verm": "property",
         "alter": "age", "weitkred": "other_installment_plans", "wohn": "housing", "bishkred": "number_credits",
         "beruf": "job", "pers": "people_liable", "telef": "telephone", "gastarb": "foreign_worker", "kredit": "credit_risk"}

# From codetable.txt in the same download. The ordered codes (employment, rate, residence, credits) stay numbers.
WORDS = {
    "status": {1: "no checking account", 2: "below 0 DM", 3: "0 to 200 DM", 4: "200 DM or more"},
    "credit_history": {0: "delays before", 1: "critical account", 2: "no credits or all paid",
                       3: "paid duly so far", 4: "all paid at this bank"},
    "purpose": {0: "other", 1: "new car", 2: "used car", 3: "furniture", 4: "radio or television", 5: "appliances",
                6: "repairs", 7: "education", 8: "vacation", 9: "retraining", 10: "business"},
    "savings": {1: "unknown or none", 2: "below 100 DM", 3: "100 to 500 DM", 4: "500 to 1000 DM", 5: "1000 DM or more"},
    "personal_status_sex": {1: "male, divorced or separated", 2: "female not single, or male single",
                            3: "male, married or widowed", 4: "female, single"},
    "other_debtors": {1: "none", 2: "co-applicant", 3: "guarantor"},
    "property": {1: "unknown or none", 2: "car or other", 3: "savings or life insurance", 4: "real estate"},
    "other_installment_plans": {1: "bank", 2: "stores", 3: "none"},
    "housing": {1: "for free", 2: "rent", 3: "own"},
    "job": {1: "unskilled, non-resident", 2: "unskilled, resident", 3: "skilled", 4: "manager or highly qualified"},
    "people_liable": {1: "3 or more", 2: "0 to 2"},
    "telephone": {1: "no", 2: "yes"},
    "foreign_worker": {1: "yes", 2: "no"},
    "credit_risk": {0: "bad", 1: "good"},
}


def main():
    with urllib.request.urlopen(SOURCE, timeout=30) as response:
        download = zipfile.ZipFile(io.BytesIO(response.read()))
    credits = pd.read_csv(download.open("SouthGermanCredit.asc"), sep=r"\s+").rename(columns=NAMES)
    for column, words in WORDS.items():
        credits[column] = credits[column].map(words)
    credits["age_band"] = pd.cut(credits["age"], [0, 30, 40, 50, 200], right=False,
                                 labels=["18 to 29", "30 to 39", "40 to 49", "50 and over"])
    credits.to_csv(MY_TABLE.csv, index=False)
    print(f"{len(credits):,} credits, {credits.shape[1]} columns, saved to {MY_TABLE.csv}")
    print(f"bad: {(credits['credit_risk'] == 'bad').mean():.1%}")


if __name__ == "__main__":
    main()
