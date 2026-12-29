# oversampler of the positive windows
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from core.draws import cycle_groups
from core.registry import OVERSAMPLERS


# generated positive windows on the lag grid and the measured windows whose observation pattern they take
class GeneratedWindows:
    # share: part of the augmented positive slots that these windows fill
    def __init__(self, temperatures, parents, share):
        self.temperatures = temperatures
        self.parents = parents
        self.share = share

    # number of generated windows
    def __len__(self):
        return len(self.parents)


# T-SMOTE (Zhao et al., IJCAI 2022): positive windows interpolated between temporal neighbours of one record
@OVERSAMPLERS.register('tsmote')
class TSmote:
    # cfg: the tsmote section of the yaml file; pipeline: the HMA object that owns the oversampler
    def __init__(self, cfg, pipeline):
        self.cfg = cfg
        self.pipeline = pipeline

    # generated windows from the measured training windows of a split
    def fit(self, records, split):
        cfg = self.cfg
        rng = self.pipeline.streams('tsmote', split.seed, split.fold, split.domain.id)
        positive, negative = self.pools(records, split, rng)
        T = self.temperatures(records, np.r_[negative, positive])
        score, spies = self.spy_scores(T, len(negative), rng)
        threshold = np.quantile(score[spies], cfg.spy_quantile)
        record, lead = records.w_rec[positive], records.lead[positive]
        first, second, alpha = self.neighbours(record, lead, score[len(negative):], threshold, rng)
        P = T[len(negative):]
        mixed = alpha[:, None] * P[first] + (1 - alpha[:, None]) * P[second]
        return GeneratedWindows(mixed.astype(np.float32), positive[first], cfg.share)

    # positive windows that may be mixed and an equal number of negative windows per unit
    def pools(self, records, split, rng):
        y = records.label[records.w_rec]
        in_training = np.isin(records.w_rec, split.train) & (records.w_fit | (y == 1))
        near = records.after & (records.lead <= self.cfg.max_lead_s)
        positive = np.flatnonzero(in_training & (y == 1) & near)
        negative = np.flatnonzero(in_training & (records.target == 0))
        units = records.unit[records.w_rec[negative]]
        return positive, cycle_groups(negative, units, self.cfg.negatives, rng)

    # temperatures of measured windows on the lag grid, last valid value carried forward
    def temperatures(self, records, ids):
        grid = self.pipeline.features.grid
        out = np.empty((len(ids), len(grid)), np.float32)
        record = records.w_rec[ids]
        for k in np.unique(record):
            own = record == k
            at = records.w_t[ids[own]][:, None] - grid
            out[own] = records.filled(k)[at.clip(0)]
        return out

    # spy classifier: a share of the negative windows is labelled positive, and the score that most of
    # them stay below separates reliable positive windows
    def spy_scores(self, T, negatives, rng):
        grid = list(self.pipeline.features.grid)
        short = self.pipeline.features.blocks[0].length - 1
        now = T[:, -1]
        short_slope = (now - T[:, grid.index(short)]) / short * 60
        long_slope = (now - T[:, 0]) / grid[0] * 60
        X = np.c_[now, short_slope, long_slope]
        y = np.r_[np.zeros(negatives), np.ones(len(T) - negatives)]
        spies = rng.choice(negatives, int(self.cfg.spy_fraction * negatives), replace=False)
        marked = y.copy()
        marked[spies] = 1
        weight = np.ones(len(y))
        weight[y == 1] = (marked == 0).sum() / (y == 1).sum()
        model = HistGradientBoostingClassifier(random_state=0, **self.cfg.classifier)
        model.fit(X, marked, sample_weight=weight)
        return model.predict_proba(X)[:, 1], spies

    # pairs of temporal neighbours and their mixing weights: leads are used as far as the mean score
    # stays above the spy threshold, and pairs are drawn in proportion to their scores
    def neighbours(self, record, lead, score, threshold, rng):
        n = self.cfg.windows
        order = np.lexsort((lead, record))
        r, s = record[order], score[order]
        new_record = np.r_[0, r[1:] != r[:-1]]
        start = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
        rank = np.arange(len(order)) - start[np.cumsum(new_record)]
        mean = np.bincount(rank, s) / np.bincount(rank)
        low = np.flatnonzero(mean < threshold)
        depth = max(int(low[0] - 1) if len(low) else int(rank.max()), 0)
        p = np.flatnonzero(rank <= depth)
        has_next = (p + 1 < len(order)) & (np.r_[r, -1][p + 1] == r[p])
        q = np.where(has_next, p + 1, p)
        k = rng.choice(len(p), 2 * n, p=s[p] / s[p].sum())
        alpha = rng.beta(np.maximum(s[p][k], 1e-3), np.maximum(s[q][k], 1e-3))
        mixed = alpha * s[p][k] + (1 - alpha) * s[q][k]
        gain = np.maximum(mixed - threshold, 0)
        gain = gain if gain.sum() > 0 else mixed
        u = rng.choice(len(k), n, p=gain / gain.sum())
        return order[p[k[u]]], order[q[k[u]]], alpha[u]
