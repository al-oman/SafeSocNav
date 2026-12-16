import numpy as np
from calibrators.calibrator import Calibrator


class GenSafeDtACI(Calibrator):
    """GenSafeNav's DtACI (dt_aci/one_step_dtai.py), behind this repo's interface.
    Adapts the RADIUS itself (online quantile tracking, no error window): each expert
    holds a radius in metres, stepped by its gamma; one expert is sampled per step.

    Defaults reproduce GenSafeNav: alpha = 0.1 per disk (no union bound), radius
    starts at (k+1)/10 m, and radii are clipped to [0, 1] m
    (crowd_sim_pred_real_gst.py:111). Set max_radius=np.inf to remove the cap."""

    def __init__(self, alpha: float = 0.1, horizon: int = 5,
                 gammas=(0.05, 0.1, 0.2), sigma: float = 1 / 1000, eta: float = 2.72,
                 max_radius: float = 1.0, union_bound: bool = False, seed: int = 0) -> None:
        super().__init__(alpha, horizon, union_bound)
        self.gammas = np.array(gammas)
        self.sigma, self.eta, self.max_radius = sigma, eta, max_radius
        self.rng = np.random.default_rng(seed)

    def _new_tracker(self, k):
        K = len(self.gammas)
        return {'r': np.full(K, (k + 1) / 10), 'w': np.ones(K), 'p': np.full(K, 1 / K),
                'cur': int(self.rng.integers(K))}

    def _radius(self, t):
        return float(np.clip(t['r'][t['cur']], 0, self.max_radius))

    def _observe(self, t, err):
        a, K = self.target, len(self.gammas)
        u = err - t['r']
        loss = a * u - np.minimum(u, 0)                      # pinball loss, as in their code
        t['r'] = t['r'] - self.gammas * (a - (t['r'] < err))  # miss -> grow, cover -> shrink
        w = t['w'] * np.exp(-self.eta * loss)
        w = (1 - self.sigma) * w / w.sum() + self.sigma / K
        t['p'] = w / w.sum()
        t['w'] = w
        t['cur'] = int(self.rng.choice(K, p=t['p']))
