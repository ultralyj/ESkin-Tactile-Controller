"""3.4.1. Episodic reward for derivative-free teacher selection, simulation only."""
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harbor.teacher_v33 import panel
from harbor.teacher_v33.policy import Control32, protect_chassis, wheel_commands
from harbor.teacher_v33.brake import decelerate


def score(data):
    # Preserve the legacy endpoint and independently score the extended prefix.
    tasks = ["Air"] * len(data["steps"])
    old = panel._score(dict(data, steps=data["first_end"]), tasks, "box")
    extended = panel._score(data, tasks, "box")
    rows = []
    for i, (a, b) in enumerate(zip(old, extended)):
        n = int(data["steps"][i])
        def take(key):
            return data[key][:n, i]
        impulse = take("armor_impulse_Ns")
        arms = impulse[:, :2] + impulse[:, 2:4]
        supported = ((arms[:, :, 0] > 2e-5).all(1) & (arms[:, :, 1] > 0).all(1)
                     & (take("height_m") > .05))
        quiet = (take("speeds") < [.03, .10, .03, .10]).all(1)
        good = supported & quiet & (take("error_m") < .02)
        streak = int(np.cumprod(good[-25:][::-1]).sum())
        settled = bool(a["clean_carry"] and b["clean_carry"] and streak == 25)
        # Signed progress on adjacent supported frames. No idle or regrasp credit.
        error = take("error_m")
        progress = float(np.clip(((error[:-1]-error[1:]) * supported[1:]
                                   * supported[:-1]).sum()/max(.02, a["initial_error_m"]), -1, 1))
        incident = sum(int(b[k]) for k in ("chassis", "wrist", "tipped"))
        lost = int(b["landed"] or b["dropped"] or b["regrasp"])
        clean = int(a["clean_carry"] and b["clean_carry"])
        reward = (1.5*progress + 2*clean + clean*streak/25
                  + 4*settled - 2*lost - 3*incident)
        fresh = take("fresh") & supported
        touch = take("forearm_N") > 0
        rows.append(dict(case=i, reward=float(reward), progress=progress, settled=settled,
                         clean=a["clean_carry"], first=a["success"], end=n,
                         quiet_ticks=streak, fresh=int(fresh.sum()),
                         dual=int((fresh & touch.all(1)).sum()), any_touch=int((fresh & touch.any(1)).sum()),
                         intervention=int(take("changed").sum()),
                         **{k:b[k] for k in ("chassis","wrist","tipped","dropped","landed","regrasp")}))
    return rows


@torch.inference_mode()
def rollout(env, actor, seed, brake_m, arm, path, deadline):
    started = time.monotonic()
    p, ids = env.p, env.ids
    assert not env.auto_reset and env.max_episode_length == 1000
    rng = torch.Generator(device=env.device).manual_seed(seed)
    cases = panel._sample_cases(torch.ones_like(ids), "box", rng, "train")
    noise = panel.clouds(cases[0], seed+1)
    static = panel._start(env, seed, cases)
    c = Control32(env, actor)
    end = torch.full_like(ids, 1000)
    first = end.clone()
    trace = {}
    stamp = torch.zeros_like(ids, dtype=torch.float)
    error = static["initial_error_m"]
    with patch("tacdex.env.sample_surface", lambda *args, **kwargs: noise[env.episode_length_buf, ids]):
        obs = env.get_observations()
        for t in range(1000):
            if t % 25 == 0 and time.monotonic() >= deadline:
                raise TimeoutError
            active = t < end
            c.features(obs)
            trigger = c.ready_mask & c.carry & ((c.slip > .003) | (c.tilt.abs() > .08))
            cmd = c.act(obs, torch.where(trigger, arm, 0).long())
            slow = c.carry & c.loaded & (error < brake_m)
            if brake_m:
                prior = obs["proprio"][:, -2:]
                factor = ((error-.016)/(brake_m-.016)).clamp(0, 1)
                desired = cmd[:, 12:] * factor[:, None]
                drive = desired + decelerate(prior-desired)
                adjust = obs["grasp_adjust"]
                protected = protect_chassis(torch.cat((cmd[:, :12], drive), 1), adjust)
                cmd = torch.where(slow[:, None], protected, cmd)
                c.drive_gate |= slow
                c.expected = protect_chassis(cmd.clamp(-1, 1), adjust)
                c.wheels = wheel_commands(env, cmd, adjust)
            obs, _, _, extra = env.step(cmd)
            m = extra["metrics"]
            error = m["error_m"]
            first = torch.where(m["success"], t+1, first)
            # A first hit opens a 1.5 s observation window within the 20 s budget.
            end = torch.minimum(end, first+75)
            end = torch.where(m["tipped"] & active, t+1, end)
            guard, delta = c.after(m["applied_action"], end == t+1)
            skin = p.skin.read()
            force = skin.force_N.reshape(len(ids), 2, 21, 16)[:, :, 14:].sum((2, 3))
            speeds = torch.stack([v.norm(dim=1) for v in
                                  (p.v[:, :2], p.v[:, 3:6], p.v[:, -6:-3], p.v[:, -3:])], 1)
            frame = dict(qpos=p.q, ctrl=p.ctrl, applied_action_50hz=m["applied_action"],
                         box_pose_50hz=torch.cat((p.pos[:, p.box], p.rot[:, p.box].flatten(1)), 1),
                         error_m=error, height_m=m["height_m"], armor_impulse_Ns=p.armor.tensor,
                         chassis_hit_50hz=m["chassis_hit"].bool(), wrist_end_N=m["wrist_end_N"],
                         dropped=m["dropped"], tipped=m["tipped"], speeds=speeds,
                         fresh=skin.ready & (skin.stamp_s > stamp), forearm_N=force,
                         changed=delta > 1e-6)
            stamp = skin.stamp_s.clone()
            if (active & (p.history_t.bool() | ~(guard <= 1e-6))).any():
                raise RuntimeError(f"physics/control audit at {t}")
            for key, value in frame.items():
                if not t:
                    trace[key] = value.new_empty((1000, *value.shape))
                trace[key][t].copy_(value)
    data = {k:v.cpu().numpy() for k,v in dict(static, **trace, steps=end,
                                               first_end=torch.minimum(first,end)).items()}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("nonfinite trajectory")
    rows = score(data)
    np.savez(path.with_suffix(".npz"), **data)
    result = dict(version="3.4.1", seed=seed, brake_m=brake_m, arm=arm, rows=rows,
                  seconds=time.monotonic()-started)
    path.with_suffix(".json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    print(path.name, round(result["seconds"], 1), {k:round(sum(r[k] for r in rows),3)
          for k in ("first","clean","settled","reward","dual","fresh","intervention")}, flush=True)
    return rows
