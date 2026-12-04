# Will this client miss next month's payment?

A bank wants to call the clients who are about to miss a payment, before they miss it. This project learns who they are from 30,000 credit card clients of a bank in Taiwan: it races three models against two baselines on five folds, sets the line from what each mistake costs, opens the test pile once, and saves the model with a short card that says how good it is, for whom, and what it leans on. Then it runs the same build on a second table.

This is the finished project. You build it yourself in `../starter/`, one step at a time.

## Set it up

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). In this folder:

```bash
uv sync
uv run python fetch_data.py
```

`uv sync` makes the project's environment in `.venv` and installs what `pyproject.toml` lists, about 200 MB. `fetch_data.py` downloads the clients from UCI's repository, about 3 MB, into `data/`. No account or key is needed.

## Run it

```bash
uv run python data.py        # split once, and score the two baselines
uv run python train.py       # the race on five folds, the pick, its line, saved to models/
uv run python evaluate.py    # the test pile, opened once, and the card in reports/
uv run pytest                # the tests
```

`train.py` takes a minute or two on a laptop, and `evaluate.py` under a minute. Each script takes `--table mine` to run on `my_table.csv` in place of the clients.

## The second table

`my_table.csv` is the South German Credit data: 1,000 credits of a bank in southern Germany, 1973 to 1975, with bad credits oversampled. `make_my_table.py` downloads it from UCI and writes its codes as words, from the code table that comes with it. `config.py` describes it as `MY_TABLE`.

The two cards are in `reports/`. Yours will match them when your code does.

## The data

- Default of Credit Card Clients, by I-Cheng Yeh: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (CC BY 4.0). `fetch_data.py` names its columns and writes its codes as words.
- South German Credit, the Statlog German credit data with its codes corrected (Grömping, 2019): https://archive.ics.uci.edu/dataset/573/south+german+credit+update (CC BY 4.0). `make_my_table.py` names its columns in English and writes its codes as words.
