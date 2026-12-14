"""PointGoal v3.0. Fixed 96-case floor-start development panel."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import load, read, tick, write_json, sha
from harbor.pointgoal.evaluation import evaluate, SEEDS, _score
from harbor.teacher22.edge_control import teacher, freeze, Residual, Control
from harbor.teacher22.edge_eval import Replay

PANEL = 31361213
PARENT = 303


class StageControl(Control):
    def __init__(self, env, actor, arm, policy, stages=("pre", "loaded")):
        super().__init__(env, actor, "E", policy)
        self.arm = arm
        self.stages = stages

    def features(self, obs):
        x = super().features(obs)
        self.loaded = self.gate
        if "loaded" not in self.stages:
            self.gate = torch.zeros_like(self.loaded)
        if self.arm in ("G", "C", "D", "S") and "pre" in self.stages:
            from .probe import early_gate
            # Match P1 lower >= .5 (tick 20) through tick 119. Feedback
            # increments ticks after building the observation.
            age = self.env.feedback.ticks[:, None]
            self.gate = self.gate | (early_gate(obs) & (age >= 21) & (age <= 120))
            x[:, 105:107] = torch.where(self.gate, self.state, 0.)
        if self.arm == "D":
            # Reconstruct both force scales BEFORE feature clipping. Only change
            # residual policy and critic inputs. F is identical for all four arms.
            p = self.env.p
            normal = p.armor.tensor[:, :2, 0].clamp_min(0) / .02
            normal = torch.where(self.env.episode_length_buf[:, None] > 0, normal, 0.)
            weight = p.fields["body_mass"][:, p.box, None] * abs(p.host.opt.gravity[2])
            x[:, 17:19] = torch.log1p(normal / weight).clamp_max(5)
            x[:, 45] = torch.log1p(normal[:, 0] / 10).clamp_max(5)
            x[:, 47] = torch.log1p(normal[:, 1] / 10).clamp_max(5)
        return x


class StagedReplay(Replay):
    def step(self, action):
        result = super().step(action)
        extra = result[3]["replay_extra"]
        extra["gate_open"] = extra["prior_load"]
        extra["prior_load"] = self.c.loaded[:, 0]
        return result


def summarize(rows):
    air = [r for r in rows if r["task"] == "Air"]
    return dict(hit=sum(r["success"] for r in rows),
                clean=[r["case"] for r in air if r["clean_carry"]],
                grasp=sum(r["grasp_lifted"] for r in air),
                drop=sum(r["dropped"] and r["grasp_lifted"] for r in air),
                **{k:sum(r[k] for r in rows) for k in ("wrist", "chassis", "tipped")})


def check(path, ref, rows, arm, stages):
    with np.load(path) as d, np.load(ref) as base:
        for k in ("initial_qpos", "size", "start", "goal", "rotation", "scoring_points",
                  "scoring_goal", "target_world", "task", "seed"):
            np.testing.assert_array_equal(d[k], base[k], err_msg=k)
        assert int(d["seed"]) == PANEL and len(rows) == 96
        mask = np.arange(len(d["edge"]))[:, None] < d["steps"][None, :]
        assert np.isfinite(d["guard_error"][mask]).all() and d["guard_error"][mask].max() <= 1e-6
        gate = d["gate_open"].astype(bool)
        force = d["armor_impulse_Ns"][:, :, :2] + d["armor_impulse_Ns"][:, :, 2:4]
        loaded = ((force[..., 0] > 2e-5) & (force[..., 1] > 0)).all(2) & (d["height_m"] > .05)
        prior = np.vstack([np.zeros_like(loaded[:1]), loaded[:-1]])
        np.testing.assert_array_equal(prior[mask], d["prior_load"][mask])
        if arm not in ("G", "C", "D", "S") or "pre" not in stages:
            np.testing.assert_array_equal(prior[mask], gate[mask])
        if "loaded" in stages:
            assert not (prior & ~gate & mask).any()
        else:
            assert not (prior & gate & mask).any()
        if arm == "F":
            assert d["delta"][mask].max() <= 1e-6
        replay = {k:d[k] for k in ("steps", "initial_error_m", "error_m", "initial_pose",
            "box_pose_50hz", "goal", "rotation", "height_m", "armor_impulse_Ns",
            "dropped", "tipped", "chassis_hit_50hz", "wrist_end_N", "start")}
        scored = _score(replay, d["task"], "box")
        assert rows == scored
        return dict(opened=int((gate & mask).sum()), early=int((gate & ~prior & mask).sum()),
                    changed=int(((d["delta"] > 1e-6) & mask).sum()),
                    guard=float(d["guard_error"][mask].max()))


def run(root, tags):
    root.mkdir(exist_ok=True)
    env, actor = teacher(96, PARENT, False)
    freeze(actor, PARENT)
    for tag in tags:
        t0 = tick()
        path = root / (tag+".npz")
        if path.exists():
            raise FileExistsError(path)
        arm = tag[0]
        net = Residual().to(env.device)
        stages = ["loaded"]
        if arm != "F":
            ck = load(root / (tag+".pt"))
            assert ck["arm"] == arm and ck["parent"] == PARENT
            net.load_state_dict(ck["policy"])
            stages = ck["stages"]
        replay = StagedReplay(env, actor, "E", net.eval())
        replay.c = StageControl(env, actor, arm, net.eval(), stages)
        with patch.dict(SEEDS, dev=PANEL):
            rows = evaluate(replay, replay, "dev", path)
        write_json(path.with_suffix(".json"), rows)
        summary = summarize(rows)
        audit = check(path, root/"F.npz", rows, arm, stages)
        report = dict(tag=tag, seed=PANEL, seconds=tick()-t0, **summary, **audit,
                      replay_sha=sha(path))
        write_json(root/(tag+"-audit.json"), report)
        print(report, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:])
