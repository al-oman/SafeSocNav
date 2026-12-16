import numpy as np
from predictors.predictor import Predictor

class ConstantVelocityAngular(Predictor):
    """Keeps each human's current speed and turn rate (constant turn rate model)."""

    def __init__(self, horizon: int = 5, dt: float = 0.25, min_step: float = 0.01) -> None:
        super().__init__(horizon, dt)
        self.min_step = min_step  # metres per step below which heading is treated as noise

    def predict(self, history: np.ndarray) -> np.ndarray:
        """history: [T, N, 2], T >= 3 -> [N, horizon, 2].
        Humans with only 2 positions fall back to straight-line CV; < 2 gives NaN."""
        d1 = history[-2] - history[-3]                    # [N, 2] previous step
        d2 = history[-1] - history[-2]                    # [N, 2] latest step
        s = np.linalg.norm(d2, axis=-1)                   # [N] speed per step (m)
        th = np.arctan2(d2[:, 1], d2[:, 0])               # [N] current heading

        w = th - np.arctan2(d1[:, 1], d1[:, 0])           # [N] turn per step
        w = np.arctan2(np.sin(w), np.cos(w))              # wrap to [-pi, pi]
        slow = (s < self.min_step) | (np.linalg.norm(d1, axis=-1) < self.min_step)
        w = np.where(slow, 0.0, w)
        w = np.nan_to_num(w)                              # only 2 positions -> no turning

        steps = np.arange(1, self.horizon + 1)            # [H]
        ths = th[:, None] + w[:, None] * steps[None, :]   # [N, H]
        moves = s[:, None, None] * np.stack([np.cos(ths), np.sin(ths)], axis=-1)  # [N, H, 2]
        return history[-1][:, None] + np.cumsum(moves, axis=1)
