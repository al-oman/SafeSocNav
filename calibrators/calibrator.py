from collections import deque
import numpy as np


class Calibrator:
    """Turns predictions into disk radii that cover the true position ~(1 - alpha) of the time.

    One tracker per (human id, steps ahead k). Each step, call update() with the
    prediction just made and the true positions just observed: every past prediction
    whose target time is now gets scored (error = distance to the true position).
    Subclasses only define how one tracker turns past errors into a radius.

    Shapes: prediction [N, H, 2] (row k = k+1 steps ahead), actual [N, 2], radii [N, H].
    """

    def __init__(self, alpha: float = 0.1, horizon: int = 5, union_bound: bool = True) -> None:
        self.alpha = alpha
        self.horizon = horizon
        # union bound: alpha/H per disk so the whole H-step path is covered 1 - alpha
        self.target = alpha / horizon if union_bound else alpha
        self.past = {}       # id -> deque of past predictions [H, 2], newest first
        self.trackers = {}   # (id, k) -> tracker state (subclass-defined)
        self.frozen = False  # True: radii stop changing (split CP after warm-up)

    def reset(self) -> None:
        self.past.clear()
        self.trackers.clear()

    def freeze(self) -> None:
        self.frozen = True

    def radii(self, ids: list[int]) -> np.ndarray:
        return np.array([[self._radius(self._tracker(i, k)) for k in range(self.horizon)] for i in ids])

    def update(self, ids: list[int], prediction: np.ndarray, actual: np.ndarray) -> np.ndarray:
        """Score past predictions against actual, then store the new prediction.
        Returns misses [N, H]: 1 miss, 0 covered, NaN not scored this step."""
        missed = np.full((len(ids), self.horizon), np.nan)
        for n, (i, pred, pos) in enumerate(zip(ids, prediction, actual)):
            buf = self.past.setdefault(i, deque(maxlen=self.horizon))
            for j, old in enumerate(buf):  # old was made j+1 steps ago; its row j targets now
                if np.isnan(old[j]).any():
                    continue  # predictor had too little history then
                t = self._tracker(i, j)
                err = float(np.linalg.norm(pos - old[j]))
                missed[n, j] = err > self._radius(t)
                if not self.frozen:
                    self._observe(t, err)
            buf.appendleft(np.asarray(pred, dtype=float))
        return missed

    def _tracker(self, i, k):
        if (i, k) not in self.trackers:
            self.trackers[(i, k)] = self._new_tracker(k)
        return self.trackers[(i, k)]

    # --- subclasses implement these three ---
    def _new_tracker(self, k: int) -> dict:
        raise NotImplementedError

    def _radius(self, t: dict) -> float:
        raise NotImplementedError

    def _observe(self, t: dict, err: float) -> None:
        raise NotImplementedError
