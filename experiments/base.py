# parts shared by every step
import pandas as pd

from augment.hma import HMA
from core.draws import Streams
from core.features import WindowFeatures
from core.records import Records
from core.split import Domain, Splitter


# base class: one step reads the config and earlier results, and writes results/<name>
class Experiment:
    name = ''

    # cfg: the yaml file; paths: data and results folders; args: command-line options
    def __init__(self, cfg, paths, args):
        self.cfg = cfg
        self.paths = paths
        self.args = args
        self.out = paths.out(self.name)
        self.streams = Streams(cfg.streams)
        self.domains = {name: Domain(name, getattr(cfg.domains, name)) for name in cfg.domains}

    # step-specific command-line options
    @staticmethod
    def add_arguments(ap):
        pass

    # options shared by the steps that loop over splits
    @staticmethod
    def add_split_arguments(ap):
        ap.add_argument('--seeds', default='', help='comma-separated seeds (default: all seeds of the config)')
        ap.add_argument('--folds', default='', help='comma-separated folds (default: all folds)')

    # work of the step
    def run(self):
        raise NotImplementedError

    # records of the preprocess step, the window features and the splitter
    def load(self):
        self.records = Records.load(self.paths.need('preprocess'), self.cfg.windows)
        self.features = WindowFeatures(self.cfg.windows)
        folds = pd.read_csv(self.paths.configs / self.cfg.data.folds)
        self.splitter = Splitter(self.records, folds, self.cfg.split, self.domains, self.streams)

    # augmentation of one domain, built from the yaml file
    def augmenter(self, domain):
        return HMA(self.cfg.augmentation, domain, self.features, self.streams)

    # (seed, fold, domain) of every fit; --seeds and --folds narrow the list
    def tasks(self):
        seeds = split_arg(self.args.seeds, int) or self.cfg.split.seeds
        folds = split_arg(self.args.folds, int) or range(self.cfg.split.folds)
        return [(s, f, d) for s in seeds for f in folds for d in self.domains.values()]


# comma-separated option as a list
def split_arg(value, cast=str):
    return [cast(v) for v in value.split(',')] if value else []
