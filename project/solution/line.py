import numpy as np


def cost(y, picked, table):
    """What one line's mistakes cost: every yes it missed, and every needless pick."""
    y, picked = np.asarray(y), np.asarray(picked, dtype=bool)
    missed = np.sum((y == 1) & ~picked)
    needless = np.sum((y == 0) & picked)
    return missed * table.cost_miss + needless * table.cost_false_alarm


def cheapest_line(y, chances, table):
    """The line, from 0.01 to 0.99, whose picks cost the least."""
    lines = np.arange(1, 100) / 100
    costs = [cost(y, chances >= line, table) for line in lines]
    return float(lines[np.argmin(costs)])
