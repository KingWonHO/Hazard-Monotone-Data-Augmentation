# summary features of the two observation windows that a warning model reads at a decision time
import numpy as np


# one observation window: its sample lags before the decision time
class Block:
    # cfg: name, length in seconds, number of samples and samples of the short rise
    def __init__(self, cfg):
        self.name = cfg.name
        self.length = cfg.length_s
        self.samples = cfg.samples
        self.rise = cfg.rise_samples
        self.lags = np.rint(np.linspace(cfg.length_s - 1, 0, cfg.samples)).astype(int)


# feature vector of a decision window
class WindowFeatures:
    SUMMARY = ['now', 'mean', 'std', 'min', 'max', 'rise', 'rise_short', 'slope', 'valid']
    QUALITY = ['observations', 'observed_span', 'observation_age', 'valid_share']

    # cfg: the windows section of the yaml file
    def __init__(self, cfg):
        self.cfg = cfg
        self.blocks = [Block(b) for b in cfg.blocks]
        self.scale = None
        self.names = ['%s_%s' % (b.name, q) for b in self.blocks for q in self.SUMMARY]
        self.names += ['%s_%s' % (b.name, q) for b in self.blocks for q in self.QUALITY]
        self.names += ['scaled_rise', 'reliability'] + ['%s_age' % b.name for b in self.blocks]
        # lag grid of generated windows: every lag that either block reads, longest first
        self.grid = np.unique(np.concatenate([b.lags for b in self.blocks]))[::-1].copy()
        self.grid_at = np.array([np.flatnonzero(self.grid <= lag)[0] for lag in range(self.grid[0] + 1)])

    # scale of the rise inside the first window: a high percentile over training windows, units weighted equally
    def fit(self, records, rows):
        block = self.blocks[0]
        units = records.unit[records.w_rec[rows]]
        values, weights = [], []
        for unit in np.unique(units):
            ids = rows[units == unit]
            if len(ids) > self.cfg.scale_windows:
                ids = ids[np.linspace(0, len(ids) - 1, self.cfg.scale_windows).astype(int)]
            T, valid, _ = self.read(records, ids, block)
            first = T[np.arange(len(T)), valid.argmax(1), None]
            rise = np.abs(T - first)[valid]
            values.append(rise)
            weights.append(np.full(len(rise), 1 / len(rise)))
        v = np.concatenate(values)
        w = np.concatenate(weights)
        order = np.argsort(v, kind='stable')
        share = np.cumsum(w[order])
        at = np.searchsorted(share / share[-1], self.cfg.scale_quantile)
        self.scale = max(self.cfg.scale_floor, float(v[order][at]))

    # samples of one block for the given windows: temperature, valid flag, second of the last observation
    def read(self, records, ids, block):
        at = records.w_t[ids][:, None] - block.lags
        inside = at >= 0
        at = at.clip(0) + records.offset[records.w_rec[ids]][:, None]
        return records.T[at], records.M[at] & inside, records.R[at]

    # feature matrix of the given windows; generated: temperatures on the lag grid that take
    # the observation pattern of these windows
    def compute(self, records, ids, generated=None):
        t = records.w_t[ids]
        columns, quality, age = [], [], []
        for block in self.blocks:
            T, valid, seen = self.read(records, ids, block)
            if generated is not None:
                lag = (t[:, None] - seen).clip(0, len(self.grid_at) - 1)
                T = np.take_along_axis(generated, self.grid_at[lag], 1)
            if block is self.blocks[0]:
                first = T[np.arange(len(T)), valid.argmax(1)]
                scaled_rise = 2 / np.pi * np.arctan((T[:, -1] - first) / self.scale)
            columns += self.summary(T, valid, block)
            q, reliability = self.quality(seen, valid, t, block)
            quality += q
            newest = np.maximum(t - seen[:, -1], 0).astype(float)
            age.append(np.where(valid[:, -1], newest / (newest + block.length), 0.))
        return np.stack(columns + quality + [scaled_rise, reliability] + age, 1).astype(np.float32)

    # level, spread, rise and slope of the valid samples of one block
    @staticmethod
    def summary(T, valid, block):
        T = np.where(valid, T, np.nan).astype(np.float32)
        n = valid.sum(1).astype(np.float32)
        row = np.arange(len(T))
        with np.errstate(all='ignore'):
            now = np.where(n > 0, T[row, block.samples - 1 - valid[:, ::-1].argmax(1)], np.nan)
            begin = np.where(n > 0, T[row, valid.argmax(1)], np.nan)
            mean = np.nansum(T, 1) / n
            centred = T - mean[:, None]
            std = np.sqrt(np.nansum(centred ** 2, 1) / n)
            low = np.where(valid, T, np.inf).min(1)
            high = np.where(valid, T, -np.inf).max(1)
            both = valid[:, -1] & valid[:, -1 - block.rise]
            recent = np.where(both, T[:, -1] - T[:, -1 - block.rise], np.nan)
            time = np.where(valid, -block.lags.astype(np.float32), np.nan)
            time = time - (np.nansum(time, 1) / n)[:, None]
            spread = np.nansum(time ** 2, 1)
            slope = np.where(spread > 0, np.nansum(time * centred, 1) / spread, np.nan)
        empty = n == 0
        low[empty] = np.nan
        high[empty] = np.nan
        return [now, mean, std, low, high, now - begin, recent, slope, n / block.samples]

    # how well one block is observed: distinct observations, the time they span, the age of the newest one
    @staticmethod
    def quality(seen, valid, t, block):
        seen = np.where(valid, seen, 0).astype(float)
        ordered = np.sort(np.where(valid, seen, np.nan), 1)
        count = (np.diff(ordered, axis=1) > 0).sum(1) + 1
        span = seen[:, -1] - seen[np.arange(len(seen)), valid.argmax(1)]
        age = np.maximum(t - seen[:, -1], 0)
        share = valid.mean(1)
        q = [np.log1p(count) / np.log(block.samples + 1),
             span / (span + block.length),
             age / (age + block.length),
             share]
        reliability = np.log(count) / np.log(block.samples) * share * block.length / (block.length + age)
        return q, reliability
