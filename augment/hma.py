# hazard-monotone augmentation (HMA)
from augment.transformed import TransformedRecord
from core.registry import OVERSAMPLERS, TRANSFORMS


# augmentation of one domain: the stages of the cell transformation and the oversampler are the classes
# that the yaml file names for the domain
class HMA:
    # cfg: the augmentation section of the yaml file; features: gives the lag grid; streams: random draws
    def __init__(self, cfg, domain, features, streams):
        self.cfg = cfg
        self.domain = domain
        self.features = features
        self.streams = streams
        self.per_record = cfg.per_record
        self.stages = []
        for name in domain.cfg.stages:
            self.stages.append(TRANSFORMS.build(name, getattr(cfg, name), self))
        self.oversampler = None
        name = domain.cfg.oversampler
        if name:
            self.oversampler = OVERSAMPLERS.build(name, getattr(cfg, name), self)

    # an earlier stage of the pipeline, by its name in the yaml file
    def stage(self, name):
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError('stage %r must come before the stage that uses it' % name)

    # transformed records of the training records of a split: runaway and hot non-runaway records only
    def transform(self, records, split):
        for stage in self.stages:
            stage.fit(records, split)
        out = []
        for k in split.train:
            if not (records.label[k] or records.hot[k]):
                continue
            for number in range(self.per_record):
                out.append(self.build(records, k, number, split))
        return out

    # one transformed record: every stage sets its parameters, then the temperature values are mapped
    def build(self, records, parent, number, split):
        new = TransformedRecord(records, parent, number, split)
        for stage in self.stages:
            stage.apply(new)
        new.T, new.M, new.R = new.sample()
        for stage in self.stages:
            new.T = stage.values(new, new.T)
        return new

    # generated positive windows of a split, or None for a domain without an oversampler
    def generate(self, records, split):
        if self.oversampler is None:
            return None
        return self.oversampler.fit(records, split)
