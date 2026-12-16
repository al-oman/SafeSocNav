from calibrators.aci import ACI


class CP(ACI):
    """Conformal prediction baselines = ACI with gamma = 0 (fixed quantile level).
    Online CP: keep calling update(). Split CP: warm up, then call freeze()."""

    def __init__(self, alpha: float = 0.1, horizon: int = 5, window: int = 100,
                 union_bound: bool = True) -> None:
        super().__init__(alpha, horizon, gamma=0.0, window=window, union_bound=union_bound)
