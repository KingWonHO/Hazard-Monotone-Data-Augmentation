# random draws shared by the split, the augmentation and the window sampler
import numpy as np


# one random-number stream per purpose; the yaml file gives the first entry of each seed
class Streams:
    # table: stream name and the first entry of its seed
    def __init__(self, table):
        self.table = dict(table)

    # generator of a named stream for a key such as (seed, fold, record)
    def __call__(self, name, *key):
        return np.random.default_rng([self.table[name]] + [int(k) for k in key])


# n items in repeated random orders of the pool
def cycle(pool, n, rng):
    rounds = int(np.ceil(n / len(pool)))
    return np.concatenate([rng.permutation(pool) for _ in range(rounds)])[:n]


# n items with equal draws per group: groups in random cycles, items cycled inside each group
def cycle_groups(items, groups, n, rng):
    names, member = np.unique(groups, return_inverse=True)
    order = cycle(np.arange(len(names)), n, rng)
    out = np.empty(n, int)
    for j in range(len(names)):
        at = np.flatnonzero(order == j)
        if len(at):
            out[at] = cycle(items[member == j], len(at), rng)
    return out
