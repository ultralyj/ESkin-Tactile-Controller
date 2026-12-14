"""v2.2.5 frozen F teacher and two-dimensional post-load correction."""
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import normalize

from harbor.pointgoal.core import load, read, sha
from tacdex.cartesian import protect_chassis
from .authority_model import wheel_commands
from .loaded_model import prepare

RUNS = Path(__file__).resolve().parents[1] / "runs"
OLD = RUNS / "teacher22-loaded01"
WEIGHTS = read(RUNS / "teacher22-slip05/spec.json")["weights"]
OLD_DIM = 21 + 70 + 14 + 2


def teacher(n, seed, training):
    if "4060" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected local RTX 4060")
    wrapper, alg, _ = prepare(n, seed, training, "F")
    env = wrapper.env if training else wrapper
    return env, alg.get_policy()


def freeze(actor, parent):
    path = OLD / f"{parent}-F.pt"
    if sha(path) != WEIGHTS[str(parent)] or actor.condition != "F" or actor.mode != "B":
        raise ValueError("F checkpoint or control mode mismatch")
    actor.load_state_dict(load(path), strict=True)
    actor.requires_grad_(False).eval()


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = network(OLD_DIM + 8, 2)
        nn.init.zeros_(self.mean[-1].weight)
        nn.init.zeros_(self.mean[-1].bias)
        self.log_std = nn.Parameter(torch.full((2,), .15).log())

    def forward(self, x):
        return self.mean(x)


def correct(base, kin, home, limits, roll_sign, prev, raw, gate):
    # Normalized absolute offsets. Rate limits correspond to 1 mm and 4 mrad.
    target = raw.tanh()
    diff = target - prev
    step = torch.stack((diff[:, 0].clamp(-.1, .1), diff[:, 1].clamp(-.08, .08)), 1)
    state = torch.where(gate, prev + step, 0.)
    tips = kin[:, :6].reshape(-1, 2, 3)
    inward = normalize(tips[:, 1]-tips[:, 0], dim=1) * (.01 * state[:, :1])
    move = torch.stack((inward, -inward), 1)
    inverse = kin[:, 42:60].reshape(-1, 2, 3, 3)
    dq = (inverse @ move[..., None]).squeeze(-1)
    roll = .05 * state[:, 1:] * roll_sign
    delta = torch.cat((dq.clamp(-.09, .09), roll[..., None], torch.zeros_like(dq[:, :, :2])), 2)
    delta = delta.flatten(1)
    low, high = limits.unbind(1)
    arms = base[:, :12]
    offset = arms * torch.where(arms >= 0, high-home, home-low) + delta
    cmd = offset / torch.where(offset >= 0, high-home, home-low)
    adjusted = torch.where(delta != 0, cmd.clamp(-1, 1), arms)
    saturated = ((step != diff).any(1) | (dq.abs() > .09).any((1, 2))
                 | ((cmd.abs() >= 1) & (delta != 0)).any(1))
    return torch.cat((adjusted, base[:, 12:]), 1), state, saturated


class Control:
    def __init__(self, env, actor, mode, policy=None):
        self.env, self.actor, self.mode, self.policy = env, actor, mode, policy
        self.state = env.p.q.new_zeros((env.num_envs, 2))
        self.edge = env.p.q.new_zeros((env.num_envs, 8))
        self.face = self.state.long()
        self.scale = self.edge.new_tensor([20., 20., 10., 10., 1., 1., 1., 1.])
        if mode not in ("F", "repeat", "R", "E"):
            raise ValueError(mode)

    def features(self, obs):
        self.base = self.actor(obs)
        self.gate = obs["supported"].bool()
        before = torch.where(self.gate, self.state, 0.)
        sensor = self.edge * self.scale if self.mode == "E" else torch.zeros_like(self.edge)
        return torch.cat((obs["teacher"], obs["physical"], self.base, before, sensor), 1).clamp(-5, 5)

    def act(self, obs, raw):
        env = self.env
        self.reference = protect_chassis(self.base.clamp(-1, 1), obs["grasp_adjust"])
        self.wheels = wheel_commands(env, self.base, obs["grasp_adjust"])
        sign = env.feedback.forearm_rotation[:, :, 2, 0].sign()
        action, self.state, self.saturated = correct(
            self.base, obs["kinematics"], env.ready, env.p.limits, sign,
            self.state, raw, self.gate)
        return action

    def after(self, actual, done):
        from tacdex.edge import observe
        env = self.env
        self.edge, self.face, self.loads = observe(
            env.p, env.episode_length_buf, self.edge, self.face)
        delta = (actual-self.reference).abs()
        wheel_error = (env.p.ctrl[:, :2]-self.wheels).abs().amax(1)
        if env.auto_reset:
            # Auto reset clears wheel targets before step returns.
            wheel_error = wheel_error.masked_fill(done, 0.)
        error = torch.maximum(wheel_error, delta[:, 12:].amax(1))
        changed = delta[:, :12].amax(1)
        error = torch.maximum(error, torch.where(self.gate[:, 0], 0., changed))
        self.state = self.state.masked_fill(done[:, None], 0.)
        return error, changed
