"""3.3.2. Direct ground-start evaluation without cloned futures or future labels."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import review
from .evidence import arm_indices, read, save
from .hold import Hold
from .hold_data import VERSION, features
from .night import Run
from .rank_check import load_models
from .ranker import ARCHIVE, MODEL_FILES, restore
from .turn import Window
from .turn_check import VERSION as TURN_VERSION
from .capacity import reserve

PANELS = {
    "ground01": (3361213, (3371213, 3381213, 3391213)),
    "ground02": (3461213, (3471213, 3481213, 3491213)),
    "ground03": (3561213, (3571213, 3581213, 3591213)),
}


class Direct(review.ClosedLoop):
    """A single decision at the first eligible observation, even for action zero."""
    version = VERSION
    def __init__(self, env, actor, path, check):
        self.c = Hold(env, actor)
        self.steps = 0
        self.check = check
        self.net = self.model_seed = None
        self.fixed = 0
        if path is not None:
            if path.suffix == ".json":
                self.fixed = read(path)["fixed"]
                if self.fixed not in (1, 2):
                    raise ValueError("Unexpected fixed control")
            else:
                self.net, self.model_seed = restore(path, env.device, self.version)
        self.bad = torch.zeros_like(env.ids, dtype=torch.bool)
        self.seen = self.bad.clone()

    def __call__(self, obs):
        if self.steps % 25 == 0:
            self.check()
        c = self.c
        history = c.features(obs)
        c.ready_mask &= ~self.seen
        self.seen |= c.ready_mask
        x = features(obs, history)
        self.bad |= ~torch.isfinite(x).all(1)
        if self.net is None:
            action = torch.full_like(c.choice, self.fixed)
        else:
            scores = self.net.rank(x)
            self.bad |= ~torch.isfinite(scores).all(1)
            value, best = scores.max(1)
            action = torch.where(value >= self.net.cut, best+1, 0)
        return c.act(obs, action)

    def step(self, action):
        result = super().step(action)
        result[3]["replay_extra"]["ctrl"] = self.c.env.p.ctrl
        return result


class TurnDirect(Direct):
    version = TURN_VERSION

    def __init__(self, env, actor, path, check):
        super().__init__(env, actor, path, check)
        self.window = Window(env.ids)

    def __call__(self, obs):
        if self.steps % 25 == 0:
            self.check()
        self.c.features(obs)
        def decide(x):
            self.bad |= ~torch.isfinite(x).all(1)
            if self.net is None:
                return torch.full_like(self.c.choice, self.fixed)
            scores = self.net.rank(x)
            self.bad |= ~torch.isfinite(scores).all(1)
            return torch.where(scores[:, 1] >= self.net.cut, 2, 0)
        return self.c.act(obs, self.window.act(self.c, obs, decide))


def physical_wins(folder, report):
    """Count a new clean carry only if the commanded joint response is in the trace."""
    with np.load(folder/"F.npz") as z:
        fsteps, q, ctrl = z["steps"], z["qpos"], z["ctrl"]
    arm_q = arm_indices()
    old = read(folder/"F.json")
    for tag, item in report.items():
        scores = read(folder/f"{tag}.json")
        hits = {r["task"]: [] for r in scores}
        hit_losses = []
        for f, y in zip(old, scores, strict=True):
            if f["task"] != y["task"] or f["case"] != y["case"]:
                raise ValueError("Incorrect scene order")
            if f["success"] and not y["success"]:
                hit_losses.append(f["case"])
            if y["success"]:
                hits[y["task"]].append(y["case"])
        item["per_task"] = {k:len(v) for k, v in hits.items()}
        with np.load(folder/f"{tag}.npz") as z:
            steps = z["steps"]
            live = np.arange(len(z["ready"]))[:, None] < steps
            if ((z["ready"] & live).sum(0) > 1).any():
                raise ValueError("More than one intervention opportunity")
            if tag == "F":
                continue
            c = item["comparison"]
            c["lost_hits"] = hit_losses
            qy, cy, delta = z["qpos"], z["ctrl"], z["delta"]
            responses, missing = {}, []
            for j in c["gained"]:
                stop = min(steps[j], fsteps[j])
                changed = np.flatnonzero(delta[:stop, j] > 1e-5)
                if not len(changed):
                    missing.append(j)
                    continue
                t = int(changed[0])
                w = slice(t, min(t+10, stop))
                move = float(np.abs(qy[w, j][:, arm_q]-q[w, j][:, arm_q]).max())
                servo = float(np.abs(cy[w, j, 2:]-ctrl[w, j, 2:]).max())
                responses[j] = dict(begin=t, servo_rad=servo, joint_rad=move)
                if min(move, servo) <= 1e-5 or old[j]["success"]:
                    missing.append(j)
            c["responses"] = responses
            c["no_evidence"] = missing
            c["eligible"] &= not (missing or hit_losses)
    save(folder/"ground.json", report)
    return report


def ground(run, model_job, check_job):
    model_root = run.root/model_job
    check = read(run.root/check_job/"result.json")
    version = check["version"]
    if check["model_job"] != model_job or version not in (VERSION, TURN_VERSION):
        raise ValueError("Incompatible supervised check")
    controller = TurnDirect if version == TURN_VERSION else Direct
    _, fit = load_models(model_root, "cpu", version)
    root = run.root/run.name
    root.mkdir()
    run.archive(ARCHIVE+["rank_check.py", "rank_ground.py", "review.py", "turn.py", "turn_check.py", "capacity.py"])
    seed, holds = PANELS[run.name]
    models = dict(zip(("first", "second"), (model_root/f for f in MODEL_FILES), strict=True))
    controls = {}
    if not {3, 4, 5} <= set(fit["info"]["blocked"]):
        raise ValueError("Unapproved option set")
    for j in ((2,) if controller == TurnDirect else (1, 2)):
        if j not in fit["info"]["blocked"]:
            name = "fixed"+str(j)
            controls[name] = root/(name+".json")
            save(controls[name], dict(version=version, fixed=j))
    def evaluate(tag, scene_seed, candidates):
        run.status(stage="ground", panel=tag, seed=scene_seed, p2_passed=check["passed"])
        with reserve(), patch.object(review, "ClosedLoop", controller):
            batch = review._batch(root/tag, scene_seed, candidates, run.check)
        return physical_wins(root/tag, batch)
    dev = evaluate("dev", seed, {**models, **controls})
    primary = check["passed"] and all(dev[t]["comparison"]["eligible"] for t in models)
    report = dict(version=version, check_job=check_job, model_job=model_job, p2_passed=check["passed"],
                  dev=dev, eligible=primary, status="diagnostic_only", test="sealed")
    save(root/"result.json", report)
    if primary:
        panels = [evaluate("hold"+str(i), s, models) for i, s in enumerate(holds, 1)]
        verdict = review._paired(panels)
        if any(p[t]["comparison"]["no_evidence"] or p[t]["comparison"]["lost_hits"]
               for p in panels for t in models):
            verdict["status"] = "failed"
        report.update(held=panels, paired=verdict, status=verdict["status"])
        save(root/"result.json", report)
    return report["status"]


if __name__ == "__main__":
    root, job, model, check = sys.argv[1:]
    Run(root, job, 6600).execute(ground, model, check)
