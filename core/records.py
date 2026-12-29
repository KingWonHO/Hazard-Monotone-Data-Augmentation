# records of the cohort and their decision windows
import numpy as np
import pandas as pd


# one table row, one 1 Hz trace and the decision windows of each record
class Records:
    STRATA = 4      # hot non-runaway, other non-runaway, runaway before the positive lead, positive
    COLUMNS = ['key', 'source', 'group', 'unit', 'role', 'label', 't_trigger', 't_onset', 'record_end_s']

    # table: one row per record; T, M, R: traces stored back to back; w_*: record, time and use of each window
    def __init__(self, table, T, M, R, length, w_rec, w_t, w_fit, rule, transformed_of=None):
        self.table = table.reset_index(drop=True)
        self.T, self.M, self.R = T, M, R
        self.length = np.asarray(length)
        self.offset = np.r_[0, np.cumsum(self.length)[:-1]]
        self.w_rec, self.w_t, self.w_fit = w_rec, w_t, w_fit
        self.rule = rule
        self.transformed_of = transformed_of
        for name in self.COLUMNS:
            setattr(self, name, self.table[name].to_numpy())
        reached = np.logical_or.reduceat((T >= rule.hot_temperature_c) & M, self.offset)
        self.hot = reached & (self.label == 0)
        self.label_windows()

    # lead time, training target, stratum and record index of every window
    def label_windows(self):
        y = self.label[self.w_rec]
        self.lead = self.t_onset[self.w_rec] - self.w_t
        self.after = self.w_t >= self.t_trigger[self.w_rec]
        positive = self.lead <= self.rule.positive_lead_s
        self.target = np.where((y == 0) | ~self.after, 0, np.where(positive, 1, -1))
        last = self.T[self.offset[self.w_rec] + self.w_t]
        hot = last >= self.rule.hot_temperature_c
        self.stratum = np.where(y == 0, np.where(hot, 0, 1), np.where(positive, 3, 2))
        edge = np.r_[0, np.cumsum(np.bincount(self.w_rec, minlength=len(self.table)))]
        self.windows_of = [np.arange(edge[k], edge[k + 1]) for k in range(len(self.table))]

    # temperature, valid flag and observation second of one record
    def trace(self, k):
        a = self.offset[k]
        b = a + self.length[k]
        return self.T[a:b], self.M[a:b], self.R[a:b]

    # temperature with the last valid value carried forward
    def filled(self, k):
        T, M, _ = self.trace(k)
        last = np.maximum.accumulate(np.where(M, np.arange(len(M)), -1))
        return T.astype(float)[np.where(last < 0, M.argmax(), last)]

    # transformation interval: trigger to onset, or to the end of a non-runaway record
    def interval(self, k):
        n = self.length[k]
        a = int(np.clip(np.floor(self.t_trigger[k]), 0, n - 1))
        end = np.floor(self.t_onset[k]) if self.label[k] else n - 1
        return a, int(np.clip(end, a, n - 1))

    # a copy with transformed records appended; their windows keep the decision times of the parent
    def extended(self, transformed, per_record):
        rule = self.rule
        rows, T, M, R = [], [self.T], [self.M], [self.R]
        length = list(self.length)
        w_rec, w_t, w_fit = [self.w_rec], [self.w_t], [self.w_fit]
        transformed_of = np.full((len(self.table), per_record), -1)
        for new in transformed:
            runaway = bool(self.label[new.parent])
            first = self.w_t[self.windows_of[new.parent][0]]
            t = np.arange(first, len(new.T), rule.stride_s)
            if runaway:
                t = t[t < new.t_onset]
            if not len(t):
                continue
            transformed_of[new.parent, new.number] = len(length)
            row = self.table.iloc[new.parent].to_dict()
            rows.append(dict(row, t_onset=new.t_onset, record_end_s=new.record_end_s, role='transformed'))
            w_rec.append(np.full(len(t), len(length)))
            w_t.append(t)
            w_fit.append(np.ones(len(t), bool) if runaway else t + rule.positive_lead_s <= new.record_end_s)
            length.append(len(new.T))
            T.append(new.T)
            M.append(new.M)
            R.append(new.R)
        table = pd.concat([self.table, pd.DataFrame(rows)], ignore_index=True)
        cat = np.concatenate
        return Records(table, cat(T), cat(M), cat(R), length, cat(w_rec), cat(w_t), cat(w_fit), rule, transformed_of)

    # arrays written by the preprocess step
    def save(self, folder):
        self.table.assign(hot=self.hot).to_csv(folder / 'records.csv', index=False)
        np.savez(folder / 'traces.npz', T=self.T, M=self.M, R=self.R, length=self.length,
                 w_rec=self.w_rec, w_t=self.w_t, w_fit=self.w_fit)

    # records written by the preprocess step
    @classmethod
    def load(cls, folder, rule):
        table = pd.read_csv(folder / 'records.csv')
        z = np.load(folder / 'traces.npz')
        return cls(table, z['T'], z['M'], z['R'], z['length'], z['w_rec'], z['w_t'], z['w_fit'], rule)

    # joins the corpus traces with the record table and keeps the decision windows before onset
    @classmethod
    def build(cls, table, traces, rule):
        T, M, R, length, w_rec, w_t, w_fit = [], [], [], [], [], [], []
        for k, row in enumerate(table.itertuples()):
            z = traces[row.key]
            t = z['ends'] if row.label == 0 else z['ends'][z['ends'] < row.t_onset]
            T.append(z['T'])
            M.append(z['M'])
            R.append(z['R'])
            length.append(len(z['T']))
            w_rec.append(np.full(len(t), k))
            w_t.append(t)
            w_fit.append(np.ones(len(t), bool) if row.label else t + rule.positive_lead_s <= row.record_end_s)
        cat = np.concatenate
        return cls(table, cat(T), cat(M), cat(R), length, cat(w_rec), cat(w_t), cat(w_fit), rule)
