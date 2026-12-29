# first step: from the Zenodo corpus to the records of the cohort
import pandas as pd

from core.corpus import Corpus
from core.records import Records
from core.registry import EXPERIMENTS
from experiments.base import Experiment


# joins the corpus windows into 1 Hz records and lists the decision windows of the cohort
@EXPERIMENTS.register('preprocess')
class Preprocess(Experiment):
    # writes results/preprocess/records.csv and traces.npz
    def run(self):
        table = pd.read_csv(self.paths.configs / self.cfg.data.records)
        corpus = Corpus(self.paths.windows, self.cfg.data.channel)
        traces = corpus.traces(table.key.to_numpy())
        missing = sorted(set(table.key) - set(traces))
        if missing:
            message = '%d records are not in %s, e.g. %s'
            raise FileNotFoundError(message % (len(missing), self.paths.windows, missing[0]))
        records = Records.build(table, traces, self.cfg.windows)
        records.save(self.out)
        print('records %d, windows %d, seconds %d' % (len(table), len(records.w_t), len(records.T)))
        print(table.groupby(['source', 'role', 'label']).size().unstack(fill_value=0).to_string())
