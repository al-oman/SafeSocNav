import numpy as np


def draw_predictions(ax, preds: np.ndarray, color: str = 'tab:orange') -> list:
    """Draw predicted paths [N, H, 2] on ax. Returns the added artists so the caller can remove them."""
    artists = []
    for path in preds:
        if np.isnan(path).any():
            continue  # not enough history yet
        artists += ax.plot(path[:, 0], path[:, 1], '.-', color=color, markersize=4, linewidth=1)
    return artists


def draw_disks(ax, preds: np.ndarray, radii: np.ndarray, body_radius=0.0,
               color: str = 'tab:orange') -> list:
    """Draw a calibrated disk around each predicted point.
    preds [N, H, 2], radii [N, H]. Drawn radius = calibrated radius + body_radius (the human's
    own size, scalar or one per human [N]), so the disk is the keep-out zone. Infinite radii and NaN points are skipped."""
    import matplotlib.pyplot as plt
    artists = []
    H = preds.shape[1]
    body = np.broadcast_to(body_radius, len(preds))
    for path, rs, b in zip(preds, radii, body):
        for k, (pt, r) in enumerate(zip(path, rs)):
            if np.isnan(pt).any() or not np.isfinite(r):
                continue
            # fade with lookahead so near-term disks stand out
            c = plt.Circle(pt, r + b, color=color, fill=True, alpha=0.25 * (1 - k / (H + 1)), linewidth=0)
            ax.add_artist(c)
            artists.append(c)
    return artists
