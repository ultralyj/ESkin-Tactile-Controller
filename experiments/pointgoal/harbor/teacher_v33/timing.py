"""3.3.3. Separate the onset of arm holding from that of yaw feedback.

Columns are schedules, not actuator IDs. The base implementation can only see
0, 1, 2. No alternate arm correction or change to forward speed is possible.
This is a diagnostic on training sources only. Not accepted by the v3.3.2 gate.
"""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import panel
from .capacity import reserve
from .evidence import read, save
from .hold import Hold
from .night import Run
from .pilot import initial_rows, validate_servo


SCHEDULES = ("F", "arms_only", "pivot215", "pivot160", "pivot100", "pivot060")
DISTANCES_M = (0., 0., .215, .160, .100, .060)


class Timed(Hold):
    """One initial plan. Once the extra yaw feedback engages, never turn it off by distance."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.schedule = torch.zeros_like(self.choice)
        self.enabled = torch.zeros_like(self.used)
        self.thresholds = self.state.new_tensor(DISTANCES_M)

    def act(self, obs, choices=None):
        if choices is not None:
            self.schedule = torch.where(self.ready_mask, choices, self.schedule)
        ctx = obs["context"]
        eligible = self.loaded & self.air & self.carry & ~self.ended
        latch = self.phase | ((ctx[:, 28] < .215) & (ctx[:, 31].abs() > .29))
        self.enabled |= (eligible & latch & (self.schedule >= 2)
                         & (ctx[:, 28] < self.thresholds[self.schedule]))
        mode = torch.where(self.schedule == 0, 0, torch.where(self.enabled, 2, 1))
        self.choice = torch.where(self.used, mode, self.choice)
        # The inherited controller never receives a schedule as an actuator ID.
        return super().act(obs, mode if choices is not None else None)

    def after(self, actual, done):
        result = super().after(actual, done)
        self.schedule.masked_fill_(done, 0)
        self.enabled &= ~done
        return result


def verify_motion(path, sources):
    """Measure actual wheel change relative to the immediate yaw alternative."""
    with np.load(path) as z:
        audit, steps, at, modes = z["audit"], z["steps"], z["branch_frame"], z["choice"]
        if ((modes < 0) | (modes > 2)).any():
            raise ValueError("Unverified actuator in timing study")
    result = []
    for i in range(len(sources)):
        base = i*len(SCHEDULES)
        ref = base+2
        values = []
        for k in range(len(SCHEDULES)):
            col = base+k
            end = min(steps[ref], steps[col])
            t = slice(at[col], end)
            yaw = audit[t, col, 23] > .5
            eligible = audit[t, col, 22] > .5
            both = eligible & (audit[t, ref, 22] > .5)
            if (yaw & ~eligible).any() or (k < 2 and yaw.any()):
                raise ValueError("Premature or unauthorized yaw")
            turn = audit[t, col, 10:12]
            diff = np.abs(turn-audit[t, ref, 10:12]).max(1)
            changed = both & ~yaw & (audit[t, ref, 23] > .5) & (diff > 1e-5)
            values.append(dict(schedule=SCHEDULES[k], yaw_frames=int(yaw.sum()),
                               wheel_frames_vs_pivot=int(changed.sum()),
                               max_rad_s=float(diff[changed].max()) if changed.any() else 0.))
        result.append(values)
    return result


def describe(pairs, motions, blocked):
    by_name = {}
    known = {r["source"] for r in pairs if any(a["repeated"] for a in r["actions"][1:3])}
    new = set()
    for col, name in enumerate(SCHEDULES):
        rows = [r["actions"][col] for r in pairs]
        wins = {r["source"] for r, option in zip(pairs, rows) if option["repeated"]}
        novel = [r["source"] for i, r in enumerate(pairs) if r["source"] in wins-known
                 and col >= 3 and col not in blocked
                 and all(not s["clean"] for a in r["actions"][1:3] for s in a["repeats"])
                 and all(m[i][col]["wheel_frames_vs_pivot"] for m in motions)]
        new.update(novel)
        by_name[name] = dict(clean=[sum(a["repeats"][j]["clean"] for a in rows) for j in range(2)],
            repeated=len(wins), unique=novel, blocked=col in blocked,
            lost=[r["source"] for r,a in zip(pairs,rows) if any(v["lost"] for v in a["repeats"])],
            new_events={k:[r["source"] for r,a in zip(pairs,rows) if any(
                k in v["added"] for v in a["repeats"])] for k in ("wrist","chassis","tipped")})
    return dict(version="3.3.3", n=len(pairs), known=len(known), incremental=sorted(new),
                schedules=by_name, student_updates=0, ppo_updates=0, test="sealed")


@torch.inference_mode()
def probe(run, part):
    pool = run.root/"batch00"
    if read(pool/"spec.json")["seed"] != 431303 or not 0 <= part < 4:
        raise ValueError("Only the original training scenes are allowed")
    blocked = set()
    if part:
        for k in range(part):
            report = read(run.root/("timing%02d"%k)/"summary.json")
            if not k and len(report["incremental"]) < 3:
                raise ValueError("Early pilot did not support expansion")
            blocked.update(i for i,n in enumerate(SCHEDULES) if report["schedules"][n]["blocked"])
    folder = run.root/run.name
    folder.mkdir()
    run.archive(["timing.py", "hold.py", "pilot.py", "policy.py", "panel.py", "night.py",
                 "capacity.py", "PLAN.md", "evidence.py"])
    indices = initial_rows(pool, part)
    width = len(SCHEDULES)
    ids = np.repeat(indices, width)
    if not indices or len(ids) > panel.N:
        raise ValueError("Invalid training block")
    save(folder/"protocol.json", dict(version="3.3.3", indices=indices, names=SCHEDULES,
         radii_m=DISTANCES_M, blocked_slots=sorted(blocked), baseline=sha(Path(__file__).with_name("hold.py")),
         training_pool="batch00", actuator_whitelist=[0,1,2], test="sealed"))
    run.status(stage="timing_control", rows=len(indices), block=part)
    with reserve():
        replay = panel.Replay(pool, len(ids))
    modes = replay.env.ids % width
    for slot in blocked:
        modes.masked_fill_(modes == slot, 0)
    def schedule(c, obs, t):
        return modes if not t else None
    runs, moves = [], []
    states = [replay.rows[k] for k in indices]
    for j in (0, 1):
        run.status(repetition=j)
        out = folder/f"batch-{j}"
        with patch.object(panel, "Control32", Timed):
            scores, _ = replay.play(ids, schedule, out, run.check)
        if replay.env.p.history_t.any():
            raise ValueError("Insufficient physics capacity")
        path = out.with_suffix(".npz")
        proof = validate_servo(path, replay.env.p.arm_q, width)
        save(folder/f"servo-{j}.json", proof)
        for row, response in zip(scores, proof, strict=True):
            if not response or not response["ok"]:
                row["changed"] = 0
        runs.append(scores)
        moves.append(verify_motion(path, states))
    pairs = panel.paired(states, runs, blocked)
    report = describe(pairs, moves, blocked)
    save(folder/"slots.json", pairs)
    save(folder/"motion.json", moves)
    save(folder/"summary.json", report)
    return "timing_diagnostic"


if __name__ == "__main__":
    root, job, block = sys.argv[1:]
    if job != "timing%02d"%int(block):
        raise ValueError("Incorrect diagnostic job name")
    Run(root, job, 1300).execute(probe, int(block))
