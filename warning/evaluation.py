# record-level warning scores and detection rates at fixed false-alarm caps
import numpy as np
import pandas as pd


# highest score of each evaluated record: over all its windows, before the trigger, and early enough for each lead
class Scorer:
    # cfg: the evaluation section of the yaml file
    def __init__(self, cfg, features):
        self.cfg = cfg
        self.features = features

    # one row per evaluation and held-out record of a split
    def score(self, model, records, split):
        rows = []
        for role, members in [('evaluation', split.evaluation), ('held_out', split.held_out)]:
            for k in members:
                ids = records.windows_of[k]
                if len(ids):
                    rows.append(dict(role=role, key=records.key[k], **self.peaks(model, records, k, ids)))
        return pd.DataFrame(rows)

    # peaks of one record
    def peaks(self, model, records, k, ids):
        z = model.score(self.features.compute(records, ids)).astype(float)
        row = dict(peak=z.max())
        if records.label[k]:
            after = records.after[ids]
            row['pre_peak'] = self.highest(z, ~after)
            for lead in self.cfg.leads_s:
                row['peak_%d' % lead] = self.highest(z, after & (records.lead[ids] >= lead))
        return row

    # highest score among the chosen windows
    @staticmethod
    def highest(z, chosen):
        return float(z[chosen].max()) if chosen.any() else np.nan


# detection rates of one condition, with paired resampling of experimental units and seeds
class DetectionRate:
    # scores: all score rows of the run; seeds: seeds of the run
    def __init__(self, cfg, scores, seeds):
        self.cfg = cfg
        self.caps = np.array(cfg.false_alarm_caps)
        units = sorted(scores.unit.unique())
        self.unit_at = {unit: i for i, unit in enumerate(units)}
        self.seeds = list(seeds)
        rng = np.random.default_rng(cfg.bootstrap.seed)
        self.unit_weight = self.draws(len(units), cfg.bootstrap.draws, rng)
        self.seed_weight = self.draws(len(self.seeds), cfg.bootstrap.draws, rng)

    # row 0: every item once; the other rows: items resampled with replacement
    @staticmethod
    def draws(n, count, rng):
        rows = [np.ones(n)]
        for _ in range(count):
            rows.append(np.bincount(rng.integers(0, n, n), minlength=n))
        return np.vstack(rows)

    # weights of the given units in every draw
    def weight(self, units):
        return self.unit_weight[:, [self.unit_at[u] for u in units]]

    # lowest thresholds at which the weighted share of hot non-runaway records with an alarm stays within each cap
    def thresholds(self, peaks, weight):
        order = np.argsort(-peaks, kind='stable')
        cumulative = np.cumsum(weight[:, order], 1)
        total = cumulative[:, -1:]
        out = np.empty((len(weight), len(self.caps)))
        for j, cap in enumerate(self.caps):
            first_over = (cumulative > cap * total + 1e-9).argmax(1)
            out[:, j] = np.nextafter(peaks[order][first_over], np.inf)
        return out

    # detection rate (%) at each lead for the rows of one condition and domain: an alarm after the trigger
    # and at least the lead before onset, with no alarm before the trigger, averaged over the caps
    def rates(self, scores):
        hit, total = {}, {}
        for (seed, fold), rows in scores.groupby(['seed', 'fold']):
            hot = rows[rows.hot & (rows.role == 'evaluation')]
            weight = self.weight(hot.unit)
            weight = np.where(weight.sum(1, keepdims=True) > 0, weight, 1)
            t = self.thresholds(hot.peak.to_numpy(), weight)[:, :, None]
            of_seed = self.seed_weight[:, [self.seeds.index(seed)]]
            for role, role_weight in self.cfg.role_weights.items():
                for lead in self.cfg.leads_s:
                    p = rows[(rows.role == role) & (rows['eligible_%d' % lead] == 1)]
                    if not len(p):
                        continue
                    w = self.weight(p.unit) * of_seed * role_weight
                    hit[lead] = hit.get(lead, 0) + (self.detected(p, lead, t) * w).sum(1)
                    total[lead] = total.get(lead, 0) + w.sum(1)
        out = {}
        for lead in hit:
            out['R%d' % lead] = 100 * hit[lead] / np.where(total[lead] > 0, total[lead], np.nan)
        out['mean'] = sum(out.values()) / len(out)
        return out

    # share of the caps at which each runaway record is detected, for every draw
    @staticmethod
    def detected(rows, lead, thresholds):
        before = rows.pre_peak.fillna(-np.inf).to_numpy()
        early = rows['peak_%d' % lead].to_numpy()
        return ((before < thresholds) & (early >= thresholds)).mean(1)

    # point value, 95% percentile interval and two-sided tail probability of a difference between draws
    @staticmethod
    def interval(difference):
        d = difference[1:][np.isfinite(difference[1:])]
        below = (1 + (d <= 0).sum()) / (len(d) + 1)
        above = (1 + (d >= 0).sum()) / (len(d) + 1)
        return dict(difference=float(difference[0]),
                    low=float(np.percentile(d, 2.5)),
                    high=float(np.percentile(d, 97.5)),
                    p=float(min(1., 2 * min(below, above))))
