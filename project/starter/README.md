# Will this client miss next month's payment?

A bank wants to call the clients who are about to miss a payment, before they miss it. In this project you learn who they are from 30,000 credit card clients of a bank in Taiwan: you race three models against two baselines on five folds, set the line from what each mistake costs, open the test pile once, and save the model with a short card that says how good it is, for whom, and what it leans on. Then you run the same build on a table of your own.

You build it here, one step at a time. `GUIDE.md` has the steps: each one names the file you write and the test that tells you it works. `../solution/` is the finished project, to read when you are stuck or to compare with at the end.

## Set it up

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). In this folder:

```bash
uv sync
uv run python fetch_data.py
uv run pytest
```

`uv sync` makes the project's environment in `.venv` and installs what `pyproject.toml` lists, about 200 MB. `fetch_data.py` downloads the clients from UCI's repository, about 3 MB, into `data/`. `uv run` runs a command in that environment, so there is nothing to activate. The tests fail at first: each step of `GUIDE.md` names the test it makes pass. No account or key is needed.

## Run it

Once its steps are done, each script runs on its own:

```bash
uv run python data.py        # split once, and score the two baselines
uv run python train.py       # the race on five folds, the pick, its line, saved to models/
uv run python evaluate.py    # the test pile, opened once, and the card in reports/
```

## The data

Default of Credit Card Clients, by I-Cheng Yeh: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (CC BY 4.0). `fetch_data.py` names its columns and writes its codes as words.
