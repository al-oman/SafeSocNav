from collections import deque
import numpy as np

class History:

    def __init__(self, len_hist: int = 5) -> None:
        self.len_hist = len_hist
        self.tracks = {}  # human id -> deque of (x, y), newest last

    def update(self, ids: list[int], positions: np.ndarray) -> None:
        """ids: one per human; positions: [N, 2] matching (x, y) per human."""
        for i, pos in zip(ids, positions):
            if i not in self.tracks:
                self.tracks[i] = deque(maxlen=self.len_hist)
            self.tracks[i].append(np.asarray(pos, dtype=float))

    def get(self) -> tuple[list[int], np.ndarray]:
        """Returns (ids, hist) with hist [T, N, 2], NaN-padded for short tracks."""
        ids = list(self.tracks)
        hist = np.full((self.len_hist, len(ids), 2), np.nan)
        for n, i in enumerate(ids):
            track = np.array(self.tracks[i])      # [t, 2], t <= len_hist
            hist[-len(track):, n] = track         # fill from the end (newest last)
        return ids, hist

    def reset(self) -> None:
        self.tracks.clear()
