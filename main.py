# entry point: uv run python main.py --exp <name> [options]
import argparse

import augment
import experiments
import warning
from core.config import Config
from core.paths import Paths
from core.registry import EXPERIMENTS


# reads the options, loads the yaml file and runs the chosen step
def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--exp', choices=list(EXPERIMENTS))
    known, _ = pre.parse_known_args()
    ap = argparse.ArgumentParser(description='Hazard-monotone augmentation (HMA) for thermal-runaway early warning')
    ap.add_argument('--exp', required=True, choices=list(EXPERIMENTS), help='step to run (see README)')
    ap.add_argument('--config', default='configs/hma.yaml', help='hyperparameters of the run')
    ap.add_argument('--data', default='data/tr-corpus', help='unpacked Zenodo corpus')
    ap.add_argument('--results', default='results', help='output root')
    if known.exp:
        EXPERIMENTS[known.exp].add_arguments(ap)
    args = ap.parse_args()
    step = EXPERIMENTS.build(args.exp, Config.load(args.config), Paths(args.data, args.results), args)
    step.run()


if __name__ == '__main__':
    main()
