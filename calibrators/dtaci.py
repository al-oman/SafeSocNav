import numpy as np
from calibrators.calibrator import Calibrator


class DtACI(Calibrator):
    """ACI with gamma chosen online (Gibbs & Candes 2022), ported from ped_sim/aci.py.
    Each tracker runs one ACI dial per gamma in GAMMA_GRID and plays their weighted
    average level; weights follow each dial's pinball loss, with a small fixed-share
    mix back to uniform so a dial can recover after a regime change."""

    GAMMA_GRID = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)

    def __init__(self, alpha: float = 0.1, horizon: int = 5, window: int = 100,
                 span: int = 100, union_bound: bool = True) -> None:
        super().__init__(alpha, horizon, union_bound)
        self.window = window
        self.gammas = np.array(self.GAMMA_GRID)
        K, a = len(self.gammas), self.target
        # theory defaults from the paper for a `span`-step horizon of interest
        self.eta = np.sqrt(3 / span) * np.sqrt(
            (np.log(K * span) + 2) / (a ** 2 * (1 - a) ** 3 + (1 - a) ** 2 * a ** 3))
        self.share = 1 / (2 * span)

    def _new_tracker(self, k):
        K = len(self.gammas)
        return {'alpha_t': np.full(K, self.target), 'w': np.full(K, 1 / K), 'scores': []}

    def _radius(self, t):
        if not t['scores']:
            return np.inf
        level = np.clip(1 - (t['w'] * t['alpha_t']).sum(), 0, 1)
        return float(np.quantile(t['scores'], level))

    def _observe(self, t, err):
        s = t['scores']
        if s:
            a = t['alpha_t']
            beta = 1 - np.mean(np.array(s) <= err)               # level that would have just covered
            miss = err > np.quantile(s, np.clip(1 - a, 0, 1))    # per-dial outcome
            loss = self.target * (beta - a) + np.maximum(0, a - beta)
            w = t['w'] * np.exp(-self.eta * loss)
            w = (1 - self.share) * w + self.share * w.mean()
            t['w'] = w / w.sum()
            t['alpha_t'] = a + self.gammas * (self.target - miss)
        t['scores'] = (s + [err])[-self.window:]
