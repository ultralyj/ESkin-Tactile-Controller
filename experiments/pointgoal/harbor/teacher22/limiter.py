"""v2.2.1 deterministic, same-state actuator audit. Only the live policy advances physics."""
import copy
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np
import torch

from harbor.pointgoal import evaluation
from harbor.pointgoal.core import load, sha, write_json
from tacdex.cartesian import protect_chassis
from tacdex.model import action_targets, RADIUS, TRACK
from tacdex.physics import Physics
from .model import build


def servo(ctrl, targets, rates):
    step = rates * .002
    for _ in range(10):
        ctrl = ctrl + (targets - ctrl).clamp(-step, step)
    return ctrl


class Audit:
    def __init__(self, env, actor, parent):
        self.env, self.actor, self.parent = env, actor, parent
        self.off = copy.deepcopy(actor)
        self.off.variant = "B"
        self.off.drive_scale = 0.
        self.none = copy.deepcopy(self.off)
        self.none.scale.zero_()
        self.frames = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        p = self.env.p
        obs = self.env.get_observations()
        # Branch off: same policy without its extra arm and independent base heads.
        # All off: also remove the small inherited arm correction, before armor alignment.
        actions = torch.cat((action, self.off(obs), self.none(obs), self.parent(obs)), 0)
        adjust = obs["grasp_adjust"].repeat(4, 1)
        safe = protect_chassis(actions.clamp(-1, 1), adjust)
        shadow = SimpleNamespace(targets=torch.empty_like(safe[:, :12]),
                                 ctrl=torch.empty_like(safe[:, 12:]))
        Physics.command(shadow, *action_targets(safe, self.ready, p.limits))
        target = shadow.targets.view(4, -1, 12)
        wheel = shadow.ctrl.view(4, -1, 2)
        commanded = servo(p.ctrl[:, 2:].clone(), target, p.rates)
        before = p.ctrl[:, 2:].clone()
        raw = self.actor.raw_delta
        forward, yaw = raw[:, 0] * .35, raw[:, 1] * .8
        requested = torch.stack(((forward + yaw*TRACK/2)/RADIUS,
                                 -(forward - yaw*TRACK/2)/RADIUS), 1)
        result = self.env.step(action)
        residual = torch.cat((commanded[0]-p.ctrl[:, 2:], wheel[0]-p.ctrl[:, :2],
                              target[0]-p.targets), 1).abs().amax(1, keepdim=True)
        self.frames.append(torch.cat((
            residual, target[0]-before, p.ctrl[:, 2:]-before,
            target[0]-target[1], p.ctrl[:, 2:]-commanded[1],
            p.ctrl[:, 2:]-commanded[2], p.ctrl[:, 2:]-commanded[3],
            requested, p.ctrl[:, :2]-wheel[1], p.ctrl[:, :2]-wheel[3],
            actions[:self.num_envs, :12]-actions[self.num_envs:2*self.num_envs, :12],
        ), 1))
        return result


def describe(diff, valid, request=None):
    a = np.abs(diff)
    peak = a.max(-1)
    sides = (peak > 1e-5) & valid
    n = int(valid.sum())
    result = dict(frames=n, cases=int(valid.any(0).sum()),
                  changed_cases=int(sides.any(0).sum()), changed_frames=int(sides.sum()),
                  changed_axes=int((a[valid] > 1e-5).sum()), total_axes=n*a.shape[-1],
                  mean_peak=float(peak[valid].mean()) if n else None,
                  p95_peak=float(np.percentile(peak[valid], 95)) if n else None,
                  above_001=int(((peak > .001) & valid).sum()),
                  above_01=int(((peak > .01) & valid).sum()))
    if request is not None:
        b = np.abs(request)
        denom = float(b[valid].sum(dtype=np.float64))
        result.update(request_frames=int(((b.max(-1) > 1e-5) & valid).sum()),
                      requested_axes=int((b[valid] > 1e-5).sum()),
                      within_1e5=int(((np.abs(diff-request).max(-1) <= 1e-5) & valid).sum()),
                      l1_ratio=float(a[valid].sum(dtype=np.float64)/denom) if denom else None)
    return result


def report(path, frames):
    with np.load(path) as d:
        valid = np.arange(len(frames))[:, None] < d["steps"][None]
        arms = d["armor_impulse_Ns"][:, :, :2] + d["armor_impulse_Ns"][:, :, 2:4]
        dual = (arms[..., 0] > 2e-5).all(-1)
        carried = dual & (arms[..., 1] > 0).all(-1) & (d["height_m"] > .05)
        pre = ~np.maximum.accumulate(dual, axis=0)
        before_drop = ((d["dropped"].any(0)[None]) & ~d["dropped"]
                       & ((d["dropped"].argmax(0)[None]-np.arange(len(frames))[:, None]) <= 25))
        air = (d["task"] == "Air")[None]
    if not np.isfinite(frames[valid]).all() or frames[..., 0][valid].max() > 2e-6:
        raise RuntimeError("Shadow does not match live actuator commands")
    result = dict(max_validation_error=float(frames[..., 0][valid].max()))
    for name, mask in (("all", valid), ("pre_dual", pre), ("dual", dual),
                       ("lifted", carried), ("air_lifted", carried & air),
                       ("air_before_drop", before_drop & air)):
        m = valid & mask
        result[name] = dict(
            servo=describe(frames[..., 13:25], m, frames[..., 1:13]),
            extra_arm=describe(frames[..., 37:49], m, frames[..., 25:37]),
            all_arm=describe(frames[..., 49:61], m),
            vs_parent_arm=describe(frames[..., 61:73], m),
            wheel=describe(frames[..., 75:77], m, frames[..., 73:75]),
            vs_parent_wheel=describe(frames[..., 77:79], m),
            raw_arm=describe(frames[..., 79:91], m))
    return result


def main(root):
    src = Path("harbor/runs/teacher22-pilot01")
    root.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    evaluation.SEEDS["dev"] = 221213
    env, alg, _ = build(48, 221213, "C", False)
    parent = alg.get_policy().eval()
    for tag in ("C", "D"):
        actor = copy.deepcopy(parent)
        actor.load_state_dict(load(src / (tag+".pt")), strict=True)
        actor.variant = tag
        audit = Audit(env, actor, parent)
        replay = root / (tag+".npz")
        rows = evaluation.evaluate(audit, actor, "dev", replay)
        write_json(root / (tag+".json"), rows)
        frames = torch.stack(audit.frames).cpu().numpy()[:max(round(r["seconds"]*50) for r in rows)]
        np.savez_compressed(root / (tag+"-commands.npz"), frames=frames)
        summary = report(replay, frames)
        summary.update(tag=tag, sha=sha(src / (tag+".pt")), elapsed=time.perf_counter()-start)
        write_json(root / (tag+"-audit.json"), summary)
        print(tag, summary["max_validation_error"], summary["all"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
