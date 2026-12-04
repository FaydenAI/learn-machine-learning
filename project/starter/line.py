import numpy as np


def cost(y, picked, table):
    """What one line's mistakes cost: every yes it missed, and every needless pick."""
    y, picked = np.asarray(y), np.asarray(picked, dtype=bool)
    # TODO(step 2.4): count the missed yeses and the needless picks, and price each
    raise NotImplementedError("step 2.4")


def cheapest_line(y, chances, table):
    """The line, from 0.01 to 0.99, whose picks cost the least."""
    lines = np.arange(1, 100) / 100
    # TODO(step 2.4): the cost of every line, and the line that costs the least
    raise NotImplementedError("step 2.4")
