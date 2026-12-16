"""Compare predictors x calibrators on the same recorded episodes.

1. Run the sim once per episode and record every human's position (ORCA robot,
   invisible to humans, so the crowd doesn't depend on any method).
2. Replay each predictor x calibrator over those recordings, step by step,
   exactly as test_sim.py would online.
3. Score each prediction made at time t against the true future positions,
   using the radii the calibrator gave *at time t* (what a planner would have used).

Usage: python tests/eval_calibration.py --episodes 50 --alpha 0.1
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowd_nav.configs.config import Config
from crowd_sim.envs.crowd_sim_var_num import CrowdSimVarNum
from predictors import History, ConstantVelocity, ConstantVelocityAngular
from calibrators import ACI, CP, DtACI, GenSafeDtACI

PREDICTORS = {'cv': ConstantVelocity, 'cva': ConstantVelocityAngular}
CALIBRATORS = {
    'cp': lambda a, H: CP(alpha=a, horizon=H),
    'aci': lambda a, H: ACI(alpha=a, horizon=H),
    'dtaci': lambda a, H: DtACI(alpha=a, horizon=H),
    'gensafe': lambda a, H: GenSafeDtACI(alpha=a, horizon=H),  # their defaults: per-disk alpha, 1 m cap
    'gensafe_ub': lambda a, H: GenSafeDtACI(alpha=a, horizon=H, union_bound=True, max_radius=np.inf),
}


def record_episodes(config, n_episodes):
    """Returns a list of (ids, positions [T, N, 2]) per episode."""
    env = CrowdSimVarNum()
    env.configure(config)
    env.phase = 'test'
    env.thisSeed = config.args.seed
    env.nenv = 1
    episodes = []
    for ep in range(n_episodes):
        print(f'\r  recording episode {ep + 1}/{n_episodes}', end='', flush=True)
        env.reset()
        ids = [h.id for h in env.humans]
        frames, done = [], False
        while not done:
            frames.append([env.humans[ids.index(i)].get_position() for i in ids])
            _, _, done, _ = env.step(None)
        frames.append([env.humans[ids.index(i)].get_position() for i in ids])
        episodes.append((ids, np.array(frames, dtype=float)))
    print()
    return episodes


def evaluate(episodes, make_pred, make_cal, H):
    """Replay one predictor x calibrator. Returns per-k errors, misses, radii and path misses."""
    errs, miss, rad, path_miss = [[] for _ in range(H)], [[] for _ in range(H)], [[] for _ in range(H)], []
    for ids, X in episodes:                       # X: [T, N, 2]
        hist, pred, cal = History(8), make_pred(), make_cal()
        T = len(X)
        for t in range(T):
            hist.update(ids, X[t])
            _, h = hist.get()
            P = pred.predict(h)                   # [N, H, 2], row k = t + k + 1
            if cal:
                cal.update(ids, P, X[t])
                R = cal.radii(ids)                # [N, H] radii in force at time t
            if t + H >= T:
                continue                          # not enough future left to score the whole path
            future = X[t + 1:t + H + 1].transpose(1, 0, 2)        # [N, H, 2]
            e = np.linalg.norm(future - P, axis=-1)               # [N, H]
            ok = ~np.isnan(e).any(axis=1)                         # humans with a valid prediction
            for k in range(H):
                errs[k] += list(e[ok, k])
            if cal:
                finite = ok & np.isfinite(R).all(axis=1)          # skip warm-up (radius = inf)
                m = e[finite] > R[finite]                         # [n, H]
                for k in range(H):
                    miss[k] += list(m[:, k])
                    rad[k] += list(R[finite, k])
                path_miss += list(m.any(axis=1))
    return errs, miss, rad, path_miss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--predictors', nargs='+', default=list(PREDICTORS), choices=list(PREDICTORS))
    parser.add_argument('--calibrators', nargs='+', default=list(CALIBRATORS), choices=list(CALIBRATORS))
    parser.add_argument('--out', default='results/calibration.csv')
    args = parser.parse_known_args()[0]

    config = Config()
    H, dt = config.sim.predict_steps, config.env.time_step
    print(f'recording {args.episodes} episodes ({config.sim.human_num} humans, H={H}, dt={dt})...')
    episodes = record_episodes(config, args.episodes)

    rows = []
    n_combos, i = len(args.predictors) * len(args.calibrators), 0
    for p_name in args.predictors:
        make_pred = lambda: PREDICTORS[p_name](horizon=H, dt=dt)
        for c_name in args.calibrators:
            i += 1
            print(f'  [{i}/{n_combos}] {p_name} x {c_name} ...', end='', flush=True)
            t0 = time.time()
            errs, miss, rad, path_miss = evaluate(episodes, make_pred,
                                                  lambda: CALIBRATORS[c_name](args.alpha, H), H)
            rows.append({
                'predictor': p_name, 'calibrator': c_name, 'alpha': args.alpha,
                'ADE': np.mean([np.mean(e) for e in errs]), 'FDE': np.mean(errs[-1]),
                'path_coverage': 1 - np.mean(path_miss),           # whole H-step tube covered
                **{f'cov_k{k + 1}': 1 - np.mean(miss[k]) for k in range(H)},
                **{f'radius_k{k + 1}': np.mean(rad[k]) for k in range(H)},
                'n_paths': len(path_miss),
            })
            print(f' done in {time.time() - t0:.1f}s', flush=True)

    keys = ['predictor', 'calibrator', 'ADE', 'FDE', 'path_coverage', 'cov_k1', f'cov_k{H}', 'radius_k1', f'radius_k{H}']
    print(f'\ntarget path coverage >= {1 - args.alpha:.2f}')
    print(' '.join(f'{k:>13s}' for k in keys))
    for r in rows:
        print(' '.join(f'{r[k]:>13.3f}' if isinstance(r[k], float) else f'{r[k]:>13s}' for k in keys))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'\nsaved {args.out}')


if __name__ == '__main__':
    main()
