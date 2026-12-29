# rule that marks the onset of a runaway in a source
import numpy as np


# onset rule on a 1 Hz temperature series, used to recheck transformed hot non-runaway records
class OnsetRule:
    # cfg: the onset_rule section of a domain
    def __init__(self, cfg):
        self.cfg = cfg

    # True if the series holds the rate for the hold time above the minimum temperature and then rises further
    def met(self, x):
        cfg = self.cfg
        fast = np.diff(x) >= cfg.rate_c_per_s
        held = np.convolve(fast, np.ones(cfg.hold_s), 'valid') == cfg.hold_s
        for t in np.flatnonzero(held) + cfg.hold_s:
            later = x[t:t + cfg.within_s + 1]
            if x[t] > cfg.min_temperature_c and later.max() - x[t] >= cfg.rise_c:
                return True
        return False
