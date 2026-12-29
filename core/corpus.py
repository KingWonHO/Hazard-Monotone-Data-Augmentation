# reader of the Zenodo corpus
import numpy as np


# 60 s windows of the corpus, joined into one 1 Hz surface-temperature trace per record
class Corpus:
    PARTS = ['train', 'val', 'test', 'test_zeroshot']

    # folder: windows/W60_native of the corpus; channel: name of the temperature channel
    def __init__(self, folder, channel):
        self.folder = folder
        self.channel = channel

    # trace of every requested record, by record key
    def traces(self, keys):
        out = {}
        for part in self.PARTS:
            z = np.load(self.folder / (part + '.npz'))
            record = z['experiment']
            wanted = np.unique(record[np.isin(record, keys)])
            if not len(wanted):
                continue
            names = [str(v) for v in z['features']]
            value = names.index(self.channel)
            age = names.index('age__' + self.channel)
            X = z['X'][:, :, [value, age]]
            mask = z['mask'][:, :, value]
            end = np.rint(z['t_end']).astype(int)
            for key in wanted:
                rows = np.flatnonzero(record == key)
                rows = rows[np.argsort(end[rows])]
                out[str(key)] = self.join(X[rows], mask[rows], end[rows])
        return out

    # overlapping windows written onto one time axis: temperature, valid flag, second of the last observation
    @staticmethod
    def join(X, mask, end):
        n = end[-1] + 1
        at = end[:, None] - np.arange(X.shape[1] - 1, -1, -1)
        T = np.full(n, np.nan, np.float32)
        age = T.copy()
        M = np.zeros(n, bool)
        T[at] = X[:, :, 0]
        age[at] = X[:, :, 1]
        M[at] = mask > 0
        observed = np.arange(n) - age.astype(np.float64)
        changed = (T[1:] != T[:-1]) | (M[1:] != M[:-1]) | (observed[1:] > observed[:-1] + 1e-4)
        fresh = np.r_[True, changed]
        R = np.maximum.accumulate(np.where(fresh, np.arange(n), 0)).astype(np.int32)
        return dict(T=T, M=M, R=R, ends=end)
