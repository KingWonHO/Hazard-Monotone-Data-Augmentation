# second stage of the cell transformation
import numpy as np

from augment.base import Transform
from augment.hazard import ActivationEnergy, DwellProfile
from core.draws import cycle
from core.registry import TRANSFORMS


# rate transfer: the time a runaway record spends per degree follows the heating-rate shape of a donor
# record, inside the bounds that keep the hazard-monotone condition
@TRANSFORMS.register('rate_transfer')
class RateTransfer(Transform):
    # uses the temperature shift, which must come first in the stage list
    def __init__(self, cfg, pipeline):
        super().__init__(cfg, pipeline)
        self.shift = pipeline.stage('temperature_shift')
        self.energy = ActivationEnergy(cfg.activation_energy)

    # dwell profiles, activation energies and donor draws of the training records
    def fit(self, records, split):
        self.records = records
        self.profiles = {k: DwellProfile(records, k, self.cfg) for k in split.train}
        self.energy.fit(records, split.train, self.profiles)
        self.plans = {k: self.plan(k, split) for k in split.train if records.label[k]}

    # donor and transfer strength of every transformed record of one runaway record
    def plan(self, k, split):
        r = self.records
        own = self.profiles[k]
        pool = []
        for j in split.train:
            same_kind = r.source[j] == r.source[k] and r.label[j]
            if same_kind and r.unit[j] != r.unit[k] and self.profiles[j].duration >= 1:
                pool.append(j)
        if not pool or own.duration < 1:
            return None
        pool = np.array(pool)
        rng = self.pipeline.streams('donor', 1000 * split.seed + split.fold, k)
        distance = np.abs(np.array([self.profiles[j].top for j in pool]) - own.top)
        nearest = pool[np.argsort(distance, kind='stable')[:self.cfg.donors]]
        donors = cycle(nearest, self.pipeline.per_record, rng)
        strength = rng.uniform(*self.cfg.strength, self.pipeline.per_record)
        return donors, strength

    # log dwell of the donor minus that of the record on their shared degrees, moved by half the range,
    # clipped and tapered to zero at both ends
    def difference(self, own, donor):
        first = max(own.first, donor.first)
        last = min(own.first + len(own.log_dwell), donor.first + len(donor.log_dwell))
        if last - first < self.cfg.min_bins:
            return first, np.zeros(0)
        of_donor = donor.log_dwell[first - donor.first:last - donor.first]
        of_record = own.log_dwell[first - own.first:last - own.first]
        q = np.roll(of_donor - of_record, (last - first) // 2)
        k = np.arange(len(q))
        taper = np.clip(np.minimum(k + 1, len(q) - k) / self.cfg.taper_bins, 0, 1)
        limit = np.log(self.cfg.profile_clip)
        return first, np.clip(q, -limit, limit) * taper

    # heating-rate multiplier of a runaway record, kept within exp(-M) <= rho <= max_speedup
    def apply(self, new):
        first, log_rho = 0, np.zeros(0)
        plan = self.plans.get(new.parent) if new.side < 0 else None
        if plan is not None:
            donor, strength = plan[0][new.number], plan[1][new.number]
            first, q = self.difference(self.profiles[new.parent], self.profiles[donor])
            log_rho = self.bounded(new, first, -strength * q)
            if len(q):
                new.retime(first, log_rho)
                new.audit.update(donor=self.records.key[donor], strength=float(strength),
                                 clipped_degrees=int((log_rho != -strength * q).sum()))
        self.check(new, first, log_rho)

    # the two heating-rate bounds: the speed-up cap everywhere, and from the minimum temperature the
    # slow-down that the temperature shift leaves room for
    def bounded(self, new, first, log_rho):
        log_rho = np.minimum(log_rho, np.log(self.cfg.max_speedup))
        theta = first + np.arange(len(log_rho), dtype=float)
        hot = theta >= self.cfg.min_temperature_c
        margin = self.shift.margin(theta[hot], new.shift, self.energy.of(new.parent))
        log_rho[hot] = np.maximum(log_rho[hot], -margin)
        return log_rho

    # hazard-monotone condition on the degrees at or above the minimum temperature that the record visits:
    # the hazard index of a runaway record does not fall, that of a hot non-runaway record does not rise
    def check(self, new, first, log_rho):
        envelope = new.envelope()
        theta = np.arange(int(np.ceil(envelope[0])), int(np.floor(envelope[-1])) + 1, dtype=float)
        theta = theta[theta >= self.cfg.min_temperature_c]
        rate = np.zeros(len(theta))
        if len(log_rho):
            at = (theta - first).astype(int)
            inside = (at >= 0) & (at < len(log_rho))
            rate = np.where(inside, log_rho[at.clip(0, len(log_rho) - 1)], 0.)
        change = rate + self.shift.margin(theta, new.shift, self.energy.of(new.parent))
        wrong = change * -new.side < -1e-9
        new.audit.update(energy_kj_mol=self.energy.kj_mol(new.parent), degrees=len(theta),
                         violations=int(wrong.sum()),
                         hazard_change_min=float(change.min()) if len(theta) else np.nan,
                         hazard_change_max=float(change.max()) if len(theta) else np.nan)
