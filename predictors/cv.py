import numpy as np
from predictors.predictor import Predictor

class ConstantVelocity(Predictor):

    def __init__(self, horizon: int = 5, dt: float = 0.25) -> None:
        super().__init__(horizon, dt)

    def predict(self, history: np.ndarray) -> np.ndarray:
        """history: [T, N, 2] -> [N, horizon, 2]. NaN for humans with < 2 positions."""
        last = history[-1]                                # [N, 2]
        v = (history[-1] - history[-2]) / self.dt         # [N, 2]
        steps = np.arange(1, self.horizon + 1)            # [H]
        return last[:, None] + v[:, None] * steps[None, :, None] * self.dt
