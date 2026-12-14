"""PointGoal v2.2. D only, separate paired development check for goal conditioning."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from harbor.pointgoal.core import load, sha, write_json
from harbor.pointgoal.environment import make_cases
from .model import build

SEED = 222303


@torch.inference_mode()
def trial(env, actor, wrong):
    device = env.device
    cases, tasks = make_cases(24, SEED, "box", "swap", device)
    env.rng.manual_seed(SEED + 10000000)
    env.reset(env.ids, cases)
    assert env.cached is None and not env.auto_reset
    original = env.target_world.clone()
    shown = env.ids.reshape(-1, 3).roll(-1, dims=1).flatten() if wrong else env.ids
    env.target_world.copy_(original[shown])
    env.rng.manual_seed(SEED + 20000000)
    obs = env.get_observations()
    err0, _ = env._error(env.ids)
    data = dict(start_q=env.p.q.clone(), size=env.size.clone(), goal=env.goal.clone(),
                target=original, shown=env.target_world.clone(), score=env.score_world.clone(),
                initial_cloud=obs["cloud"].clone(), initial_priv=obs["physical"].clone(),
                teacher=obs["teacher"].clone(), err0=err0, shown_case=shown, task=np.array(tasks))
    active = torch.ones_like(env.ids, dtype=torch.bool)
    invalid = ~active
    length = torch.full_like(env.ids, env.max_episode_length)
    trace = []
    for t in range(env.max_episode_length):
        action = actor(obs)
        obs, _, done, extra = env.step(action)
        metrics = extra["metrics"]
        invalid |= active & (env.p.history_t.bool() | ~torch.isfinite(env.p.q).all(1)
                             | ~torch.isfinite(action).all(1) | ~torch.isfinite(metrics["error_m"]))
        trace.append(torch.cat((metrics["error_m"][:, None], metrics["applied_action"],
                                env.p.pos[:, env.p.box]), 1))
        length = torch.where(active & done, t+1, length)
        active &= ~done
    if invalid.any() or active.any():
        raise RuntimeError("Invalid trial")
    x = torch.stack(trace)
    data.update(steps=length, error_m=x[:, :, 0], action=x[:, :, 1:15], position=x[:, :, 15:])
    return {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in data.items()}


def main(root):
    out = root / "goal-check-D"
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    env, alg, _ = build(24, SEED, "D", False)
    actor = alg.get_policy()
    actor.load_state_dict(load(root / "D.pt"), strict=True)
    actor.eval()
    right = trial(env, actor, False)
    np.savez_compressed(out / "correct.npz", **right)
    print("Correct targets evaluated", flush=True)
    wrong = trial(env, actor, True)
    np.savez_compressed(out / "permuted.npz", **wrong)
    for key in ("start_q", "size", "goal", "target", "score", "initial_priv", "teacher", "err0"):
        np.testing.assert_array_equal(right[key], wrong[key])
    np.testing.assert_array_equal(right["initial_cloud"][:, 0, :, :3],
                                  wrong["initial_cloud"][:, 0, :, :3])
    np.testing.assert_array_equal(right["start_q"], right["start_q"][wrong["shown_case"]])
    np.testing.assert_array_equal(right["target"][wrong["shown_case"]], wrong["shown"])
    assert (np.max(abs(right["target"]-wrong["shown"]), axis=(1, 2)) > 1e-5).all()

    def best(data):
        return np.array([min(data["err0"][i], data["error_m"][:n, i].min())
                         for i, n in enumerate(data["steps"])])
    a, b = best(right), best(wrong)
    delta = (b-a)*100
    groups = delta.reshape(8, 3).mean(1)
    summary = dict(seed=SEED, policy=sha(root / "D.pt"), elapsed_s=time.perf_counter()-start,
                   first_action_changed=int((abs(right["action"][0] - wrong["action"][0])
                                             .max(1) > 1e-5).sum()),
                   hits=[int((x < .02).sum()) for x in (a, b)],
                   near=[int((x < .05).sum()) for x in (a, b)],
                   mean_best_cm=[float(x.mean()*100) for x in (a, b)],
                   better=int((delta > .001).sum()), worse=int((delta < -.001).sum()),
                   by_start_gain_cm=groups.tolist(), positive_starts=int((groups > .001).sum()),
                   per_case_gain_cm=delta.tolist())
    write_json(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
