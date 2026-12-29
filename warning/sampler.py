# training windows of one fit
import numpy as np

from core.draws import cycle, cycle_groups
from core.records import Records


# windows of the transformed records, looked up by transformed record
class TransformedWindows:
    # candidate_lead_s: lead within which a window of a transformed record is a positive candidate
    def __init__(self, records, candidate_lead_s):
        self.records = records
        n = len(records.table)
        fit = np.flatnonzero(records.w_fit)
        order = np.lexsort((records.w_t[fit], records.stratum[fit], records.w_rec[fit]))
        self.by_stratum = fit[order]
        key = records.w_rec[self.by_stratum] * Records.STRATA + records.stratum[self.by_stratum]
        self.start = np.searchsorted(key, np.arange(Records.STRATA * n))
        self.count = np.bincount(key, minlength=Records.STRATA * n)
        transformed = records.w_rec >= records.transformed_of.shape[0]
        runaway = records.label[records.w_rec] == 1
        near = (records.lead <= (candidate_lead_s or 0)) & (records.lead > 0)
        self.candidates = np.flatnonzero(transformed & runaway & records.after & near)
        per_record = np.bincount(records.w_rec[self.candidates], minlength=n)
        self.edge = np.r_[0, np.cumsum(per_record)]

    # replaces measured windows by windows of the same stratum from the chosen transformed record
    def same_stratum(self, ids, number, u):
        r = self.records
        out = ids.copy()
        slot = np.flatnonzero((number >= 0) & (ids >= 0))
        target = r.transformed_of[r.w_rec[ids[slot]], number[slot]]
        slot, target = slot[target >= 0], target[target >= 0]
        key = target * Records.STRATA + r.stratum[ids[slot]]
        n = self.count[key]
        ok = n > 0
        pick = np.minimum((u[slot[ok]] * n[ok]).astype(int), n[ok] - 1)
        out[slot[ok]] = self.by_stratum[self.start[key[ok]] + pick]
        return out

    # replaces measured positive candidates by candidates of the chosen transformed record, where it has any
    def same_record(self, ids, number, u):
        r = self.records
        out = ids.copy()
        target = np.where(number >= 0, r.transformed_of[r.w_rec[ids], number.clip(0)], -1)
        n = np.where(target >= 0, self.edge[target + 1] - self.edge[target], 0)
        ok = n > 0
        pick = np.minimum((u[ok] * n[ok]).astype(int), n[ok] - 1)
        out[ok] = self.candidates[self.edge[target[ok]] + pick]
        return out


# measured windows of every training step and the slots that may take augmented windows
class Schedule:
    # draw: window of every slot, -1 where a stratum is empty
    # half: second half of each stratum after the warm-up, as the number of a transformed record, else -1
    # amount: slots that take augmented windows at the augmentation ratio, same coding
    # u: one uniform number per slot
    def __init__(self, draw, half, amount, u):
        self.draw = draw
        self.half = half
        self.amount = amount
        self.u = u


# windows, targets and generated-window rows of one fit
class TrainingSet:
    # starts empty
    def __init__(self):
        self.windows = []
        self.targets = []
        self.generated = []

    # adds the slots of one step
    def add(self, windows, targets, generated):
        self.windows.append(windows)
        self.targets.append(targets)
        self.generated.append(generated)

    # feature matrix and targets: measured and transformed windows from the records, generated ones apart
    def features(self, features, records, generated):
        windows = np.concatenate(self.windows)
        rows = np.concatenate(self.generated)
        X = features.compute(records, windows)
        made = np.flatnonzero(rows >= 0)
        if len(made):
            j = rows[made]
            X[made] = features.compute(records, generated.parents[j], generated.temperatures[j])
        return X, np.concatenate(self.targets)


# equal draws from four strata at every step, with a share of the slots given to windows of transformed
# records and to generated windows
class WindowSampler:
    # cfg: the training section; augmentation: the augmentation section; streams: random draws
    def __init__(self, cfg, augmentation, streams):
        self.cfg = cfg
        self.augmentation = augmentation
        self.streams = streams
        self.steps = cfg.warmup_steps + cfg.steps
        self.width = Records.STRATA * cfg.per_stratum
        self.stratum = np.repeat(np.arange(Records.STRATA), cfg.per_stratum)
        self.positive = self.stratum == Records.STRATA - 1

    # measured training windows of a split
    def rows(self, records, split):
        return np.flatnonzero(np.isin(records.w_rec, split.train) & records.w_fit)

    # measured windows of every step and the slots designated for augmentation
    def schedule(self, records, split):
        draw = self.draws(records, split)
        rng = self.streams('slots', split.seed, split.fold, split.domain.id)
        half = self.second_half(rng)
        u = rng.random((self.steps, self.width))
        return Schedule(draw, half, self.amount(half, split), u)

    # windows of every slot, drawn per stratum with equal draws per experimental unit
    def draws(self, records, split):
        cfg = self.cfg
        rows = self.rows(records, split)
        rng = self.streams('draw', split.seed, split.fold, int(cfg.balance_units), split.domain.id)
        draw = np.full((self.steps, self.width), -1)
        n = self.steps * cfg.per_stratum
        for c in range(Records.STRATA):
            pool = rows[records.stratum[rows] == c]
            if not len(pool):
                continue
            if cfg.balance_units:
                picked = cycle_groups(pool, records.unit[records.w_rec[pool]], n, rng)
            else:
                picked = cycle(pool, n, rng)
            draw[:, self.stratum == c] = picked.reshape(self.steps, cfg.per_stratum)
        return draw

    # after the warm-up, the second half of the slots of each stratum gets the number of a transformed record
    def second_half(self, rng):
        cfg = self.cfg
        half = np.full((self.steps, self.width), -1)
        tail = np.arange(cfg.per_stratum) >= cfg.per_stratum // 2
        size = (cfg.steps, int(tail.sum()))
        for c in range(Records.STRATA):
            slots = np.flatnonzero(self.stratum == c)[tail]
            half[cfg.warmup_steps:, slots] = rng.integers(0, self.augmentation.per_record, size)
        return half

    # slots of each stratum that take augmented windows for a ratio of augmented to measured windows;
    # ratio 1 gives the second half of every stratum
    def amount(self, half, split):
        cfg, ratio = self.cfg, self.augmentation.ratio
        rng = self.streams('amount', split.seed, split.fold, split.domain.id)
        target = cfg.per_stratum * ratio / (1 + ratio)
        extra = rng.integers(0, self.augmentation.per_record, half.shape)
        chance = rng.random((self.steps, Records.STRATA))
        out = np.full_like(half, -1)
        for c in range(Records.STRATA):
            n = np.floor(target) + (chance[:, c] < target - np.floor(target))
            on = np.arange(cfg.per_stratum)[None] >= cfg.per_stratum - n[:, None]
            own = self.stratum == c
            number = np.where(half[:, own] >= 0, half[:, own], extra[:, own])
            out[:, own] = np.where(on, number, -1)
        out[:cfg.warmup_steps] = -1
        return out

    # measured positive candidates of a domain that widens its positive windows: after the trigger and
    # within the candidate lead, units drawn equally
    def candidates(self, records, split):
        domain = split.domain.cfg
        if not domain.candidate_lead_s:
            return None
        runaway = records.label[records.w_rec] == 1
        near = records.after & (records.lead <= domain.candidate_lead_s)
        excluded = np.isin(records.source[records.w_rec], domain.candidate_exclude)
        ids = np.flatnonzero(np.isin(records.w_rec, split.train) & runaway & near & ~excluded)
        key = (split.seed, split.fold, domain.candidate_lead_s, int(bool(domain.candidate_exclude)))
        rng = self.streams('candidates', *key)
        return cycle_groups(ids, records.unit[records.w_rec[ids]], self.cfg.candidates, rng)

    # training set of one fit; records: measured records, or measured and transformed records;
    # generated: windows of the oversampler, or None
    def fill(self, records, split, generated=None):
        plan = self.schedule(records, split)
        candidates = self.candidates(records, split)
        transformed = None
        if records.transformed_of is not None:
            transformed = TransformedWindows(records, split.domain.cfg.candidate_lead_s)
        chance = self.streams('share', split.seed).random((self.steps, self.width))
        out = TrainingSet()
        for k in range(self.steps):
            ids = plan.draw[k].copy()
            used = ids >= 0
            wide = np.zeros(self.width, bool)
            made = np.zeros(self.width, bool)
            if k >= self.cfg.warmup_steps:
                if generated is not None:
                    made = (plan.amount[k] >= 0) & used & self.positive & (chance[k] < generated.share)
                if candidates is not None:
                    wide = (plan.half[k] >= 0) & used & self.positive & ~made
                ids = self.augmented(ids, k, plan, wide, made, candidates, transformed)
            y = records.target[ids]
            y[wide | made] = 1
            row = np.full(self.width, -1)
            if generated is not None:
                row = np.where(made, (plan.u[k] * len(generated)).astype(int), -1)
            out.add(ids[used], y[used], row[used])
        return out

    # windows of one step after the warm-up; wide: slots that take a positive candidate; made: slots that
    # take a generated window and keep their measured window as the source of the observation pattern
    def augmented(self, ids, k, plan, wide, made, candidates, transformed):
        u = plan.u[k]
        number = plan.amount[k].copy()
        number[wide | made] = -1
        if transformed is not None:
            ids = transformed.same_stratum(ids, number, u)
        if wide.any():
            at = u[wide] * len(candidates)
            ids[wide] = candidates[at.astype(int)]
            if transformed is not None:
                ids[wide] = transformed.same_record(ids[wide], plan.amount[k][wide], at % 1)
        return ids
