"""Download the bank's calls from the UCI Machine Learning Repository, once, into data/."""
import io
import zipfile
from urllib.request import urlopen

from calls import DATA, load_calls, split

SOURCE = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def download():
    with urlopen(SOURCE) as response:
        outer = zipfile.ZipFile(io.BytesIO(response.read()))
    # The file sits in a second zip inside the first.
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    DATA.parent.mkdir(exist_ok=True)
    DATA.write_bytes(inner.read("bank-additional/bank-additional-full.csv"))


def main():
    if not DATA.exists():
        download()
    X, y = load_calls()
    pool, y_pool, X_val, y_val = split(X, y)
    print(f"{len(X):,} calls, {y.sum():,} said yes")
    print(f"{len(pool):,} to draw tables from, {len(X_val):,} validation calls, {len(X) - len(pool) - len(X_val):,} sealed")


if __name__ == "__main__":
    main()
