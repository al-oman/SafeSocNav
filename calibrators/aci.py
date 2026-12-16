import numpy as np
from calibrators.calibrator import Calibrator


class ACI(Calibrator):
    """Adaptive conformal inference (Gibbs & Candes 2021), ported from ped_sim/aci.py.
    Adapts the quantile LEVEL alpha_t; radius = that quantile of the last `window` errors."""

    def __init__(self, alpha: float = 0.1, horizon: int = 5, gamma: float = 0.01,
                 window: int = 100, union_bound: bool = True) -> None:
        super().__init__(alpha, horizon, union_bound)
        self.gamma = gamma
        self.window = window

    def _new_tracker(self, k):
        return {'alpha_t': self.target, 'scores': []}

    def _radius(self, t):
        if not t['scores']:
            return np.inf  # no data yet: refuse to claim coverage
        return float(np.quantile(t['scores'], np.clip(1 - t['alpha_t'], 0, 1)))

    def _observe(self, t, err):
        miss = err > self._radius(t)
        t['alpha_t'] += self.gamma * (self.target - miss)
        t['scores'] = (t['scores'] + [err])[-self.window:]
