"""v2.2.3. Full ground starts and same-state wheel counterfactuals on the RTX 4060."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from harbor.pointgoal import evaluation
from harbor.pointgoal.core import load, sha, tick, write_json
from tacdex.cartesian import protect_chassis
from .authority_model import wheel_commands
from .compare import CASES, DEV, SEEDS
from .limiter import describe
from .loaded_model import prepare, select_base
from .pilot import summarize
from .verify_authority import PAIRED


class Monitor:
    def __init__(self, env, actor):
        self.env, self.actor, self.trace = env, actor, []
        actor.recording = True

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        obs = self.env.get_observations()
        a = self.actor
        adjust = obs["grasp_adjust"]
        # All three counterfactuals share state, arms, slew history and limits.
        base = torch.cat((action[:, :12], a.feedback), 1)
        head_only = torch.cat((action[:, :12], a.feedback_nominal + a.raw_delta), 1)
        head_only = select_base(protect_chassis(head_only, adjust), a.feedback, a.gate)
        feedback = wheel_commands(self.env, base, adjust)
        head = wheel_commands(self.env, head_only, adjust)
        check = wheel_commands(self.env, action, adjust)
        phys = obs["physical"]
        sample = torch.cat((obs["supported"], a.gate, obs["context"][:, 4:5],
                            obs["teacher"][:, 19:21].amin(1, keepdim=True),
                            phys[:, 18:20].norm(dim=1, keepdim=True),
                            phys[:, 58:70].abs().amax(1, keepdim=True)), 1)
        result = self.env.step(action)
        live = self.p.ctrl[:, :2]
        self.trace.append(torch.cat((sample, live, feedback, head, live-check), 1))
        return result


def run(root, tags, wait=False):
    src = Path(__file__).parent
    spec = json.loads((root/"spec.json").read_text())
    if spec["version"] != "2.2.3" or torch.cuda.get_device_name() != spec["device"]:
        raise ValueError("Unexpected model or device")
    for name, digest in spec["sources"].items():
        if sha(src/name) != digest:
            raise ValueError(f"Changed source: {name}")
    evaluation.SEEDS["dev"] = DEV
    bench, alg, _ = prepare(CASES, DEV, False, "G")
    actor = alg.get_policy().eval()
    summary = root/"summary.json"
    results = json.loads(summary.read_text()) if summary.exists() else {}
    for tag in tags:
        if tag in results:
            continue
        seed, condition = tag.split("-")
        if int(seed) not in SEEDS or condition not in ("G", "F", "off"):
            raise ValueError(tag)
        path = root/f"{seed}-{'F' if condition == 'F' else 'G'}.pt"
        if wait and not path.exists():
            print("Waiting for", path, flush=True)
            deadline = time.monotonic() + 1200
            while not path.exists() and time.monotonic() < deadline:
                time.sleep(5)
        actor.load_state_dict(load(path), strict=True)
        actor.condition = "G" if condition == "G" else "F"
        if torch.count_nonzero(actor.scale[12:]):
            raise ValueError("Unexpected inherited chassis residual")
        monitor = Monitor(bench, actor)
        print("Evaluating", tag, flush=True)
        start = tick()
        replay = root/(tag+".npz")
        rows = evaluation.evaluate(monitor, actor, "dev", replay)
        write_json(root/(tag+".json"), rows)
        trace = torch.stack(monitor.trace).cpu().numpy()
        with np.load(replay) as d, np.load(root.parent/"teacher22-authority01/T0.npz") as ref:
            for k in PAIRED:
                np.testing.assert_array_equal(d[k], ref[k], err_msg=k)
            trace = trace[:len(d["error_m"])]
            valid = np.arange(len(trace))[:, None] < d["steps"]
        supported, gate, carry = (trace[:, :, i].astype(bool) for i in range(3))
        live, feedback, head = (trace[:, :, i:i+2] for i in (6, 8, 10))
        if not np.isfinite(trace[valid]).all() or np.abs(trace[:, :, 12:][valid]).max() > 1e-6:
            raise RuntimeError("Invalid state or wheel mismatch")
        np.testing.assert_array_equal(live[valid & ~gate], feedback[valid & ~gate])
        np.testing.assert_array_equal(gate[valid], supported[valid] & (condition == "G"))
        diff = live - feedback
        np.savez_compressed(root/(tag+"-effect.npz"), valid=valid, supported=supported,
                            gate=gate, carry=carry, slip_z_m_s=trace[:, :, 3],
                            speed_m_s=trace[:, :, 4], tracking_rad=trace[:, :, 5],
                            live=live, feedback=feedback, head=head, diff=diff, route=live-head)
        entry = {k: summarize([r for r in rows if k == "all" or r["task"] == k])
                 for k in ("all", "Lift", "Air", "Ground")}
        for label, delta in (("wheel", diff), ("route", live-head), ("head", head-feedback)):
            for suffix, mask in (("", valid), ("_carry", valid & carry), ("_loaded", valid & supported)):
                entry[label+suffix] = describe(delta, mask)
        entry.update(seconds=tick()-start, checkpoint=sha(path), condition=actor.condition,
                     evaluator=sha(Path(__file__)), scoring=sha(Path(evaluation.__file__)))
        results[tag] = entry
        write_json(summary, results)
        print(tag, entry["all"], entry["Air"], entry["wheel_loaded"], flush=True)


if __name__ == "__main__":
    tags = [tag for tag in sys.argv[2:] if tag != "--wait"]
    run(Path(sys.argv[1]), tags or ["303-G", "303-off", "303-F", "404-F", "404-G", "404-off"],
        "--wait" in sys.argv[2:])
