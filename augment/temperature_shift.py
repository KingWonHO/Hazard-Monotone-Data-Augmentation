# first stage of the cell transformation
import numpy as np

from augment.base import Transform
from core.registry import TRANSFORMS


# temperature shift: runaway records move down in temperature, hot non-runaway records move up
@TRANSFORMS.register('temperature_shift')
class TemperatureShift(Transform):
    # reads the two ends of the ramp
    def __init__(self, cfg, pipeline):
        super().__init__(cfg, pipeline)
        self.low, self.high = cfg.ramp_c

    # share of the shift applied at a temperature: 0 up to the lower ramp end, 1 from the upper one
    def weight(self, T):
        return np.clip((T - self.low) / (self.high - self.low), 0, 1)

    # phi(T) = T + shift * w(T) for a signed shift
    def move(self, T, shift):
        T = T.astype(np.float64)
        return T + shift * self.weight(T)

    # largest shift that can be drawn
    def largest(self):
        return max(self.cfg.shift_c)

    # draws the size of the shift
    def apply(self, new):
        split = new.split
        rng = self.pipeline.streams('shift', split.seed, split.fold, new.parent, new.number)
        new.shift = new.side * rng.uniform(*self.cfg.shift_c)
        new.audit['shift_c'] = new.shift

    # temperature values of the transformed record
    def values(self, new, T):
        return self.move(T, new.shift).astype(np.float32)

    # change of the hazard index by the shift alone, M(theta, d); energy is E / R_g in kelvin
    def margin(self, theta, shift, energy):
        on_ramp = (theta > self.low) & (theta < self.high)
        slope = np.where(on_ramp, np.log1p(shift / (self.high - self.low)), 0)
        kelvin = 273.15
        return slope + energy * (1 / (self.move(theta, shift) + kelvin) - 1 / (theta + kelvin))
