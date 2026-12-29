# augmentation alone, with its checks
import json

import numpy as np
import pandas as pd

from augment.onset import OnsetRule
from core.registry import EXPERIMENTS
from experiments.base import Experiment


# transformed records of every split, with the check of the hazard-monotone condition and of the onset rule
@EXPERIMENTS.register('augment')
class Augment(Experiment):
    # --save also writes the augmented data
    @staticmethod
    def add_arguments(ap):
        Experiment.add_split_arguments(ap)
        ap.add_argument('--save', action='store_true',
                        help='also write the transformed records and generated windows')

    # writes results/augment/audit.csv and summary.json
    def run(self):
        self.load()
        rows = []
        for seed, fold, domain in self.tasks():
            split = self.splitter.split(seed, fold, domain)
            hma = self.augmenter(domain)
            transformed = hma.transform(self.records, split)
            rows += [dict(new.audit, seconds=len(new.T), t_onset=new.t_onset) for new in transformed]
            if self.args.save:
                self.save(transformed, hma.generate(self.records, split), split)
            message = '%s seed %d fold %d: %d transformed records'
            print(message % (domain.name, seed, fold, len(transformed)), flush=True)
        audit = pd.DataFrame(rows)
        audit.to_csv(self.out / 'audit.csv', index=False)
        summary = {}
        for name, part in audit.groupby('domain'):
            summary[name] = dict(self.summary(part), **self.largest_shift(self.domains[name]))
        (self.out / 'summary.json').write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))

    # counts of one domain; the hazard-monotone condition is checked where an activation energy is estimated
    @staticmethod
    def summary(audit):
        runaway = audit[audit.label == 1]
        hot = audit[audit.label == 0]
        out = dict(transformed_runaway_records=len(runaway), transformed_hot_non_runaway_records=len(hot))
        if 'degrees' in audit and audit.degrees.notna().any():
            out.update(temperature_coordinates_checked=int(runaway.degrees.sum()),
                       coordinates_violating_condition=int(audit.violations.sum()),
                       lowest_activation_energy_kj_mol=round(float(runaway.energy_kj_mol.min()), 2))
        return out

    # hot non-runaway records of a domain that meet its onset rule after the largest upward shift
    def largest_shift(self, domain):
        if not domain.cfg.onset_rule:
            return {}
        rule = OnsetRule(domain.cfg.onset_rule)
        shift = self.augmenter(domain).stage('temperature_shift')
        r = self.records
        members = np.flatnonzero(self.splitter.member(domain) & r.hot)
        met = [rule.met(shift.move(r.filled(k), shift.largest())) for k in members]
        return dict(hot_non_runaway_records=len(members), meeting_onset_rule_after_largest_shift=int(sum(met)))

    # transformed records of one split, stored back to back, and the generated windows
    def save(self, transformed, generated, split):
        folder = self.out / 'records'
        folder.mkdir(exist_ok=True)
        name = '%s_s%d_f%d' % (split.domain.name, split.seed, split.fold)
        rows = []
        for new in transformed:
            rows.append(dict(key=new.audit['key'], number=new.number, label=new.audit['label'],
                             seconds=len(new.T), t_onset=new.t_onset, record_end_s=new.record_end_s))
        pd.DataFrame(rows).to_csv(folder / (name + '.csv'), index=False)
        arrays = dict(T=np.concatenate([new.T for new in transformed]),
                      M=np.concatenate([new.M for new in transformed]))
        if generated is not None:
            arrays.update(generated=generated.temperatures, generated_lags=self.features.grid)
        np.savez_compressed(folder / (name + '.npz'), **arrays)
