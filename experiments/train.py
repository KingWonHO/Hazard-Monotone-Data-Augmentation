# training and scoring of the warning model
import json
import time

import pandas as pd

from core.registry import EXPERIMENTS, MODELS
from experiments.base import Experiment
from warning.evaluation import Scorer
from warning.sampler import WindowSampler


# warning model under every condition of the config, for every seed, fold and domain
@EXPERIMENTS.register('train')
class Train(Experiment):
    # --seeds and --folds
    @staticmethod
    def add_arguments(ap):
        Experiment.add_split_arguments(ap)

    # writes results/train/scores/<domain>_s<seed>_f<fold>.csv; finished splits are skipped
    def run(self):
        self.load()
        self.sampler = WindowSampler(self.cfg.training, self.cfg.augmentation, self.streams)
        self.scorer = Scorer(self.cfg.evaluation, self.features)
        folder = self.out / 'scores'
        folder.mkdir(exist_ok=True)
        for seed, fold, domain in self.tasks():
            path = folder / ('%s_s%d_f%d.csv' % (domain.name, seed, fold))
            if path.exists():
                continue
            scores, log = self.fit(seed, fold, domain)
            scores.to_csv(path, index=False)
            path.with_suffix('.json').write_text(json.dumps(log, indent=1))

    # one split: every condition is trained and scored on the evaluation and held-out records
    def fit(self, seed, fold, domain):
        split = self.splitter.split(seed, fold, domain)
        self.features.fit(self.records, self.sampler.rows(self.records, split))
        parts, log = [], []
        for name in self.cfg.conditions:
            t0 = time.monotonic()
            records, generated = self.training_data(getattr(self.cfg.conditions, name), domain, split)
            training = self.sampler.fill(records, split, generated)
            X, y = training.features(self.features, records, generated)
            model = MODELS.build(self.cfg.model.name, self.cfg.model, self.features.names)
            info = model.fit(X, y, seed)
            scores = self.scorer.score(model, self.records, split)
            parts.append(scores.assign(seed=seed, fold=fold, domain=domain.name, condition=name))
            seconds = round(time.monotonic() - t0, 1)
            added = len(records.table) - len(self.records.table)
            log.append(dict(info, condition=name, transformed_records=added, seconds=seconds))
            print('%s seed %d fold %d %s: %.0f s' % (domain.name, seed, fold, name, seconds), flush=True)
        return pd.concat(parts, ignore_index=True), log

    # records and generated windows of a condition: the measured records alone, or with the augmentation
    def training_data(self, condition, domain, split):
        if not condition.augment:
            return self.records, None
        hma = self.augmenter(domain)
        transformed = hma.transform(self.records, split)
        records = self.records.extended(transformed, hma.per_record)
        return records, hma.generate(self.records, split)
