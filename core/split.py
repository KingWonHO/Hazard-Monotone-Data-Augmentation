# folds over groups, calibration units set aside, one training set per domain
import numpy as np
import pandas as pd


# records of one seed, fold and domain, by role
class Split:
    # train, calibration, evaluation, held_out: record indices
    def __init__(self, seed, fold, domain, train, calibration, evaluation, held_out):
        self.seed, self.fold, self.domain = seed, fold, domain
        self.train, self.calibration = train, calibration
        self.evaluation, self.held_out = evaluation, held_out


# a group of data sources that is trained and evaluated together
class Domain:
    # cfg: the section of the domain in the yaml file
    def __init__(self, name, cfg):
        self.name = name
        self.id = cfg.id
        self.sources = list(cfg.sources)
        self.cfg = cfg


# evaluation splits of the cohort
class Splitter:
    # folds: fold of each group in every assignment; cfg: the split section of the yaml file
    def __init__(self, records, folds, cfg, domains, streams):
        self.records = records
        self.folds = folds
        self.cfg = cfg
        self.domains = domains
        self.streams = streams
        self.usable = np.array([len(w) > 0 for w in records.windows_of])

    # records of a domain, as a mask
    def member(self, domain):
        return np.isin(self.records.source, domain.sources)

    # split of one domain for a seed and fold
    def split(self, seed, fold, domain):
        r = self.records
        rounds = self.folds.repetition.nunique()
        assign = self.folds[self.folds.repetition == seed % rounds].set_index('group').fold
        fold_of = r.table.group.map(assign).to_numpy()
        development = (r.role == 'development') & self.usable
        train = np.flatnonzero(development & (fold_of != fold))
        evaluation = np.flatnonzero(development & (fold_of == fold))
        held_out = np.flatnonzero(r.role == 'held_out')
        aside = np.isin(r.unit[train], self.calibration_units(train, seed, fold))
        own = self.member(domain)
        pick = [train[~aside], train[aside], evaluation, held_out]
        return Split(seed, fold, domain, *[v[own[v]] for v in pick])

    # non-runaway units kept out of training, drawn group by group as listed in the yaml file
    def calibration_units(self, train, seed, fold):
        r = self.records
        rng = self.streams('calibration', seed, fold)
        frame = dict(unit=r.unit[train], runaway=r.label[train], hot=r.hot[train])
        for name, domain in self.domains.items():
            frame[name] = self.member(domain)[train]
        units = pd.DataFrame(frame).groupby('unit').max()
        units = units[units.runaway == 0]
        out = []
        for rule in self.cfg.calibration:
            keep = units[rule.domain]
            if rule.hot is not None:
                keep = keep & (units.hot == rule.hot)
            out.append(rng.permutation(units.index[keep].to_numpy())[:rule.units])
        return np.concatenate(out)
