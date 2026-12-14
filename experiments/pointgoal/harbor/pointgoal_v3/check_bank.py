"""v3.0.0 device smoke check. Run before the long paired experiment."""
import sys
from pathlib import Path

import torch

from harbor.pointgoal.core import write_json
from harbor.teacher22.edge_control import teacher, freeze, Control
from .bank import Bank


def check(dest):
    env, f = teacher(16, 303, True)
    freeze(f, 303)
    c = Control(env, f, "E")
    with torch.no_grad():
        bank = Bank(env, c)
        obs = env.get_observations()
        def advance(obs):
            x = c.features(obs)
            a = c.act(obs, torch.zeros_like(c.state))
            obs, _, done, extra = env.step(a)
            c.after(extra["metrics"]["applied_action"], done)
            return obs, x.clone(), a.clone(), env.p.q.clone()
        for _ in range(4):
            obs, *_ = advance(obs)
        snap = bank.save(env.ids)
        rng = env.rng.get_state()
        _, x, a, q = advance(obs)
        env.reset(env.ids)
        obs = bank.restore(snap, env.ids)
        env.rng.set_state(rng)
        _, x1, a1, q1 = advance(obs)
        stats = dict(features=float((x-x1).abs().max()), action=float((a-a1).abs().max()),
                     q=float((q-q1).abs().max()), fields=len(snap.data))
        print(stats)
        assert stats["features"] <= 1e-6 and stats["action"] <= 1e-6
        before = env.p.q.clone()
        bank.restore(snap, env.ids[:8], torch.arange(4, device=env.device).repeat(2))
        torch.testing.assert_close(env.p.q[8:], before[8:], atol=0, rtol=0)
        torch.testing.assert_close(env.p.q[:4], env.p.q[4:8], atol=0, rtol=0)
        write_json(dest, stats)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
