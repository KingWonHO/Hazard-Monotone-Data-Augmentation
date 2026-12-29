# heating rate per degree and the effective activation energy of the hazard index
import numpy as np


# time a record spends per degree of its rising envelope, as a smoothed logarithm
class DwellProfile:
    # k: record index; cfg: the rate_transfer section of the yaml file
    def __init__(self, records, k, cfg):
        a, b = records.interval(k)
        envelope = np.maximum.accumulate(records.filled(k)[a:b + 1])
        self.duration = b - a
        self.top = envelope[-1]
        self.first = int(np.ceil(envelope[0]))
        self.log_dwell = np.zeros(0)
        last = int(np.floor(envelope[-1]))
        if last - self.first < cfg.min_bins:
            return
        rise = np.r_[0, np.flatnonzero(np.diff(envelope) > 0) + 1]
        crossing = np.interp(np.arange(self.first, last + 1), envelope[rise], rise)
        dwell = np.log(np.maximum(np.diff(crossing), cfg.dwell_floor_s))
        kernel = np.ones(cfg.smooth_bins)
        count = np.convolve(np.ones(len(dwell)), kernel, 'same')
        self.log_dwell = np.convolve(dwell, kernel, 'same') / count

    # degrees covered by the profile
    def degrees(self):
        return self.first + np.arange(len(self.log_dwell))


# effective activation energy of each cell design, from the Arrhenius slope of the log heating rate
class ActivationEnergy:
    GAS = 8.314462618       # J / (mol K)

    # cfg: the activation_energy section of the yaml file
    def __init__(self, cfg):
        self.cfg = cfg

    # median over the runaway training records of a design; the median of all fits where a design has too few
    def fit(self, records, train, profiles):
        self.records = records
        fits = {}
        for k in train:
            slope = self.slope(k, profiles[k])
            if slope is not None:
                fits.setdefault(records.group[k], []).append(slope)
        self.pooled = float(np.median(np.concatenate(list(fits.values()))))
        self.by_design = {}
        for design, values in fits.items():
            enough = len(values) >= self.cfg.min_records and np.median(values) > 0
            self.by_design[design] = float(np.median(values)) if enough else self.pooled

    # E / R_g in kelvin of one runaway record, or None where the fit range is too short
    def slope(self, k, profile):
        records = self.records
        if not records.label[k] or not len(profile.log_dwell):
            return None
        low, high = self.cfg.fit_range_c
        theta = profile.degrees()
        at_onset = records.filled(k)[min(int(records.t_onset[k]), records.length[k] - 1)]
        use = (theta >= low) & (theta <= min(high, at_onset - self.cfg.onset_margin_c))
        if use.sum() < self.cfg.min_bins:
            return None
        log_rate = -profile.log_dwell[use]
        return -np.polyfit(1 / (theta[use] + 273.15), log_rate, 1)[0]

    # E / R_g in kelvin for a record
    def of(self, k):
        return self.by_design.get(self.records.group[k], self.pooled)

    # E in kJ/mol for a record
    def kj_mol(self, k):
        return self.of(k) * self.GAS / 1000
