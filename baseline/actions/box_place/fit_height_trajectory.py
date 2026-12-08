"""Fit and verify a v1.2 arm trajectory at a specified floor-box height in MuJoCo."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco as mj
import numpy as np

from level_motion import LIFT_SAMPLES, STEPS_PER_SAMPLE, Monitor, Settings, episode, grip
from place import HoldEnv, ROOT
from train import commands_for


def training_features(env, initial_y, initial_z):
    """Vertical rise, pitch, side load, fore/aft travel and weakest skin response."""
    d = env.d
    rotation = d.xmat[env.box].reshape(3, 3)
    side_forces = env.metrics()[4]
    skin = min(d.sensordata[indices].sum() for indices in env.touch_ids)
    return np.array([d.xpos[env.box, 2] - initial_z,
                     np.arctan2(-rotation[1, 2], rotation[2, 2]),
                     np.mean(side_forces), d.xpos[env.box, 1] - initial_y, skin])


def fit(height, settings, reference):
    """Fit lift increments at zero XY offset and yaw, then form the hold and descent."""
    env = HoldEnv((.4, .5, height), chassis_contact=True)
    env.reset()
    monitor = Monitor(env, None)
    env.monitor = monitor
    closed = grip(env, settings, monitor, None)[-1]
    model, data = env.m, env.d
    data.ctrl[env.wheels] = 0.
    initial_y, initial_z = data.xpos[env.box, 1:].copy()

    # Four independent changes to the left forearm targets, mirrored on the right.
    symmetry = np.array([[1, 1, 1, 1], [-1, 1, 1, -1]])
    basis = np.eye(4)
    epsilon = .0015
    weights = np.array([2.8, 1.2, .00022, 1.6, .006])
    signature = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(model, signature))

    def predict(command, steps):
        # Every finite difference starts with the same contact history and velocity.
        mj.mj_setState(model, data, state, signature)
        data.ctrl[env.arms] = command
        mj.mj_step(model, data, nstep=steps)
        return training_features(env, initial_y, initial_z)

    path = []
    command = closed.copy()
    for i in range(LIFT_SAMPLES):
        mj.mj_getState(model, data, state, signature)
        seed = command
        if i < 95:
            seed = command + (reference[i] - (reference[i - 1] if i else 0.))

        horizon = 2 * STEPS_PER_SAMPLE
        predicted = predict(seed, horizon)
        jacobian = np.stack([
            (predict(seed + epsilon * symmetry * axis, horizon) - predicted) / epsilon
            for axis in basis
        ], axis=1)
        progress = min(1., (i + 2) / 110)
        progress = progress * progress * (3 - 2 * progress)
        # Move 11.5 cm away from the chassis while raising the box about 10 cm.
        target = np.array([.103 * progress, 0., 36. + 8. * progress, -.115 * progress, .7])
        weighted_jacobian = weights[:, None] * jacobian
        error = weights * (target - predicted)
        adjustment = np.linalg.solve(
            weighted_jacobian.T @ weighted_jacobian + .035**2 * basis,
            weighted_jacobian.T @ error,
        )
        command = seed + symmetry * np.clip(adjustment, -.012, .012)
        features = predict(command, STEPS_PER_SAMPLE)
        if not np.isfinite(features).all() or abs(features[1]) > .10 or features[2] > 180.:
            raise RuntimeError(f"Training diverged at lift sample {i}")
        path.append(command - closed)
    return commands_for(np.array(path), LIFT_SAMPLES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=float, required=True, help="Physical box height in metres")
    parser.add_argument("--patch-height", type=float, required=True, help="Forearm IK target height in metres")
    parser.add_argument("--bias", type=float, required=True, help="Fore/aft grasp offset in metres")
    parser.add_argument("--output", type=Path, required=True, help="Destination .npz for a verified trajectory")
    args = parser.parse_args()
    if (not np.isfinite([args.height, args.patch_height, args.bias]).all()
            or min(args.height, args.patch_height) <= 0. or args.output.suffix != ".npz"):
        parser.error("Expected finite settings, positive heights and a .npz output path")
    settings = Settings(patch_height=args.patch_height, bias=args.bias)
    with np.load(ROOT / "results/v1.1/policy.npz", allow_pickle=False) as source:
        commands = fit(args.height, settings, source["commands"])
    verified = episode(commands, size=(.4, .5, args.height), settings=settings)
    print(json.dumps(verified, indent=2), flush=True)
    if not verified["passed"]:
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, commands=commands, version="1.2", height=args.height,
                            patch_height=args.patch_height, bias=args.bias)
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
