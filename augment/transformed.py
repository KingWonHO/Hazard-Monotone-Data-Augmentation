# a record made from a measured record by the cell transformation
import numpy as np


# one transformed record while it is built
class TransformedRecord:
    # parent: index of the measured record; number: which of its transformed records this is
    def __init__(self, records, parent, number, split):
        self.records = records
        self.parent = parent
        self.number = number
        self.split = split
        # -1: runaway, moves towards lower temperature; +1: hot non-runaway, moves towards higher temperature
        self.side = -1 if records.label[parent] else 1
        self.shift = 0.
        self.index = None
        self.t_onset = float(records.t_onset[parent])
        self.record_end_s = float(records.record_end_s[parent])
        self.audit = dict(seed=split.seed, fold=split.fold, domain=split.domain.name,
                          key=records.key[parent], number=number, label=int(records.label[parent]))

    # rising envelope of the parent over its transformation interval
    def envelope(self):
        a, b = self.records.interval(self.parent)
        return np.maximum.accumulate(self.records.filled(self.parent)[a:b + 1])

    # new time axis: every second of the interval lasts 1 / rho of the degree its envelope is in;
    # the onset and the end of the record move with it
    def retime(self, first, log_rho):
        a, b = self.records.interval(self.parent)
        degree = np.floor(self.envelope()[:-1]).astype(int) - first
        inside = (degree >= 0) & (degree < len(log_rho))
        step = np.where(inside, np.exp(-log_rho[degree.clip(0, len(log_rho) - 1)]), 1.)
        clock = np.r_[np.arange(a, dtype=float), a + np.r_[0, np.cumsum(step)]]
        seconds = int(np.floor(clock[-1] + 1e-9)) + 1
        source = np.interp(np.arange(seconds), clock, np.arange(b + 1))
        self.index = np.floor(source + 1e-9).astype(int).clip(0, b)
        self.t_onset = float(clock[-1] + self.t_onset - b)
        self.record_end_s = float(clock[-1] + self.record_end_s - b)

    # arrays of the transformed record before any change of the temperature values
    def sample(self):
        T, M, R = self.records.trace(self.parent)
        if self.index is None:
            return T.copy(), M.copy(), R.copy()
        T, M, seen = T[self.index], M[self.index], R[self.index]
        changed = (T[1:] != T[:-1]) | (M[1:] != M[:-1]) | (seen[1:] != seen[:-1])
        fresh = np.r_[True, changed]
        R = np.maximum.accumulate(np.where(fresh, np.arange(len(T)), 0)).astype(np.int32)
        return T, M, R
