import numpy as np

class Predictor:

    def __init__(self, horizon: int = 5, dt: float = 0.25) -> None:
        self.horizon = horizon  # number of future steps to predict
        self.dt = dt            # seconds between steps

    def predict(self, history: np.ndarray) -> np.ndarray:
        """history: [T, N, 2] past positions (NaN where missing) -> [N, H, 2] predicted positions."""
        raise NotImplementedError