# detection rates from the stored scores
import pandas as pd

from core.registry import EXPERIMENTS
from experiments.base import Experiment
from warning.evaluation import DetectionRate


# detection rates of every condition and the paired difference between two of them
@EXPERIMENTS.register('evaluate')
class Evaluate(Experiment):
    # writes results/evaluate/levels.csv and differences.csv
    def run(self):
        scores = self.scores()
        seeds = sorted(scores.seed.unique())
        metric = DetectionRate(self.cfg.evaluation, scores, seeds)
        rates = self.rates(scores, metric)
        rows = []
        for (condition, domain), rate in rates.items():
            rows.append(dict(condition=condition, domain=domain, **{m: v[0] for m, v in rate.items()}))
        levels = pd.DataFrame(rows)
        levels.to_csv(self.out / 'levels.csv', index=False)
        print('seeds %d, records %d' % (len(seeds), scores.key.nunique()))
        print(levels.pivot(index='condition', columns='domain', values='mean').round(1).to_string())
        first, second = self.cfg.evaluation.compare
        if {first, second} <= set(scores.condition):
            differences = self.differences(rates, metric, first, second)
            differences.to_csv(self.out / 'differences.csv', index=False)
            print('%s - %s' % (first, second))
            print(differences[differences.metric == 'mean'].round(3).to_string(index=False))

    # stored scores of the train step, joined with the record table
    def scores(self):
        folder = self.paths.need('train') / 'scores'
        parts = [pd.read_csv(p, float_precision='round_trip') for p in sorted(folder.glob('*.csv'))]
        table = pd.read_csv(self.paths.need('preprocess') / 'records.csv').set_index('key')
        columns = ['unit', 'hot'] + ['eligible_%d' % lead for lead in self.cfg.evaluation.leads_s]
        return pd.concat(parts, ignore_index=True).join(table[columns], on='key')

    # rates of every condition per domain, and their mean over the domains
    def rates(self, scores, metric):
        rates = {}
        for (condition, domain), rows in scores.groupby(['condition', 'domain']):
            rates[condition, domain] = metric.rates(rows)
        for condition in scores.condition.unique():
            parts = [rates[condition, d] for d in self.domains]
            rates[condition, 'overall'] = {m: sum(p[m] for p in parts) / len(parts) for m in parts[0]}
        return rates

    # first condition minus second, with the interval over the paired draws
    def differences(self, rates, metric, first, second):
        rows = []
        for domain in list(self.domains) + ['overall']:
            for m in rates[first, domain]:
                difference = rates[first, domain][m] - rates[second, domain][m]
                rows.append(dict(domain=domain, metric=m, **metric.interval(difference)))
        return pd.DataFrame(rows)
