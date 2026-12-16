import argparse
import os
import sys

import imageio
import matplotlib.pyplot as plt
import numpy as np

# allow `python tests/test_sim.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# import configs
from crowd_nav.configs.config import Config
from crowd_sim.envs.crowd_sim_var_num import CrowdSimVarNum
from predictors import History, ConstantVelocity, ConstantVelocityAngular
from calibrators import ACI, CP, DtACI, GenSafeDtACI
from viz.overlay import draw_predictions, draw_disks

PREDICTORS = {'cv': ConstantVelocity, 'cva': ConstantVelocityAngular}
CALIBRATORS = {'cp': CP, 'aci': ACI, 'dtaci': DtACI, 'gensafe': GenSafeDtACI}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--save_gif', action='store_true', help='save each episode to visualizations/')
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--predictor', choices=['none', *PREDICTORS], default='cv')
    parser.add_argument('--calibrator', choices=['none', *CALIBRATORS], default='aci')
    parser.add_argument('--alpha', type=float, default=0.1)
    args = parser.parse_known_args()[0]

    config = Config()  # robot.policy = 'orca' in crowd_nav/configs/config.py

    env = CrowdSimVarNum()
    env.configure(config)
    env.phase = 'test'
    env.thisSeed = config.args.seed
    env.nenv = 1

    history = History(len_hist=8)
    predictor = None
    if args.predictor != 'none':
        predictor = PREDICTORS[args.predictor](horizon=config.sim.predict_steps, dt=config.env.time_step)
    calibrator = None
    if predictor and args.calibrator != 'none':
        calibrator = CALIBRATORS[args.calibrator](alpha=args.alpha, horizon=config.sim.predict_steps)

    if args.visualize or args.save_gif:
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.set_xlim(-6.5, 6.5)
        ax.set_ylim(-6.5, 6.5)
        env.render_axis = ax

    if args.save_gif:
        # env.render() draws, calls plt.pause(), then erases the frame,
        # so grab the image at the pause instead of after render() returns
        frames = []
        live_pause = plt.pause

        def grab_frame(t):
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            if args.visualize:
                live_pause(t)

        plt.pause = grab_frame
        os.makedirs('visualizations', exist_ok=True)

    results = {}
    for ep in range(args.episodes):
        env.reset()
        history.reset()
        if calibrator:
            calibrator.reset()  # ids are reused by new humans each episode
        done = False
        while not done:
            history.update([h.id for h in env.humans], np.array([h.get_position() for h in env.humans]))
            ids, hist = history.get()
            preds = predictor.predict(hist) if predictor else None
            radii = None
            if calibrator:
                calibrator.update(ids, preds, hist[-1])  # score old predictions, store new ones
                radii = calibrator.radii(ids)

            if args.visualize or args.save_gif:
                # draw predictions first so env.render()'s pause/frame grab includes them
                arts = draw_predictions(env.render_axis, preds) if preds is not None else []
                if radii is not None:
                    body = {h.id: h.radius for h in env.humans}  # radii are randomized per human (0.3-0.5 m)
                    arts += draw_disks(env.render_axis, preds, radii, body_radius=[body[i] for i in ids])
                env.render()
                for a in arts:
                    a.remove()
            _, _, done, info = env.step(None)  # ORCA robot picks its own action
        outcome = type(info['info']).__name__
        results[outcome] = results.get(outcome, 0) + 1
        print(f'episode {ep}: {outcome}')

        if args.save_gif:
            path = f'visualizations/ep{ep}_{outcome}.gif'
            # one frame per sim step, so real time = time_step per frame (ms)
            imageio.mimsave(path, frames, duration=config.env.time_step * 1000, loop=0)
            print(f'saved {path}')
            frames.clear()

    print(results)


if __name__ == '__main__':
    main()
