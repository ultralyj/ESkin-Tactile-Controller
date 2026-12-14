"""Local v2.2.5 paired evaluation. All trials start from the floor."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import load, memory, tick, write_json
from harbor.pointgoal.evaluation import SEEDS, evaluate
from .edge_control import Control, Residual, RUNS, freeze, teacher


class Replay:
    def __init__(self, env, actor, mode, net):
        self.c = Control(env, actor, mode, net)
        self.steps = 0

    def eval(self):
        self.c.actor.eval()

    def __getattr__(self, name):
        return getattr(self.c.env, name)

    def __call__(self, obs):
        x = self.c.features(obs)
        raw = self.c.policy(x)
        return self.c.act(obs, raw)

    def step(self, action):
        c = self.c
        state = c.state
        result = self.c.env.step(action)
        obs, _, done, extra = result
        error, changed = c.after(extra["metrics"]["applied_action"], done)
        tips = obs["kinematics"][:, :6].reshape(-1, 2, 3)
        extra["replay_extra"] = dict(edge=c.edge, edge_face=c.face, edge_loads=c.loads,
            slip_m_s=obs["teacher"][:, 19:21], pad_z=tips[:, :, 2]-obs["context"][:, 7:8],
            prior_load=c.gate[:, 0], offset=state, delta=changed, feedback=c.reference,
            guard_error=error, saturated=c.saturated, tracking=obs["physical"][:, 58:70])
        self.steps += 1
        if self.steps % 250 == 0:
            print("frames", self.steps, flush=True)
        return result


def audit(path, ref, zero):
    with np.load(path) as d, np.load(ref) as origin:
        for key in ("initial_qpos", "size", "start", "goal", "rotation",
                    "scoring_points", "scoring_goal", "target_world"):
            np.testing.assert_array_equal(d[key], origin[key])
        mask = np.arange(len(d["edge"]))[:, None] < d["steps"][None, :]
        arms = d["armor_impulse_Ns"][:, :, :2] + d["armor_impulse_Ns"][:, :, 2:4]
        supported = ((arms[..., 0] > 2e-5) & (arms[..., 1] > 0)).all(2) & (d["height_m"] > .05)
        prior = np.vstack([np.zeros_like(supported[:1]), supported[:-1]])
        np.testing.assert_array_equal(prior[mask], d["prior_load"][mask])
        valid = mask & supported & (d["task"] == "Air")[None, :]
        edge = d["edge"]
        coverage = float((edge[:, :, 4:6] > 0).all(2)[valid].mean()) if valid.any() else 0.
        delta = d["delta"]
        guard = float(d["guard_error"][mask].max())
        if (not np.isfinite(edge[mask]).all() or not guard <= 1e-6 or
                (zero and delta[mask].max() > 1e-6)):
            raise RuntimeError("Invalid edge or F action mismatch")
        return dict(air_frames=int(valid.sum()), edge_coverage=coverage, max_leak=guard,
                    changed=int(((delta > 1e-6) & mask).sum()), opened=int((prior & mask).sum()))


def run(root, tags, test=False):
    n, seed, split = (192, 225051, "test") if test else (96, 221217, "dev")
    env, actor = teacher(n, seed, False)
    for tag in tags:
        path = root / (tag+".npz")
        if path.exists():
            raise FileExistsError(path)
        parent, label = tag.split("-")
        freeze(actor, parent)
        zero = label in ("F", "repeat")
        net = Residual().to(env.device)
        if not zero:
            folder = root.parent if test else root
            ck = load(folder / (tag+".pt"))
            if ck["tag"] != tag:
                raise ValueError(tag)
            net.load_state_dict(ck["policy"])
        ctrl = Replay(env, actor, label if zero else label[0], net.eval())
        start = tick()
        print("eval", tag, split, memory(), flush=True)
        with patch.dict(SEEDS, {split: seed}):
            rows = evaluate(ctrl, ctrl, split, replay=path)
        ref = root / "303-F.npz" if test else RUNS / "teacher22-slip05/303-F.npz"
        info = audit(path, ref, zero)
        info.update(seconds=tick()-start, hit=sum(int(r["success"]) for r in rows),
                    clean=sum(int(r["clean_carry"]) for r in rows), **memory())
        write_json(root / (tag+".json"), rows)
        write_json(root / (tag+"-audit.json"), info)
        print(tag, info, flush=True)
        if zero and not test and info["edge_coverage"] < .80:
            raise RuntimeError("Investigate edge coverage before training")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:])
