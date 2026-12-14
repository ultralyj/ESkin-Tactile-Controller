"""v2.2.2. Change only the nominal chassis command ahead of the shared drive head and protection."""
import copy
from types import SimpleNamespace

import torch

from tacdex.cartesian import protect_chassis
from tacdex.model import action_targets
from tacdex.physics import Physics
from .model import Teacher22, build


BOUND = 0.20
DRIVE_BRANCHES = ("approach", "drive", "pivot")


def route(mode, feedback, learned, initial):
    if mode == "A":
        return feedback
    if mode == "B":
        return feedback + BOUND * torch.tanh((learned-initial)/BOUND)
    if mode == "C":
        return learned
    raise ValueError(mode)


class Authority22(Teacher22):
    mode = "A"
    recording = False

    def protected_mean(self, mean, adjust, obs):
        if self.mode != "A" or self.recording:
            ctx = obs["context"]
            feedback = mean[:, 12:]
            learned = self.planner(ctx)[:, 9:]
            initial = self.reference(ctx)[:, 9:] if self.mode == "B" or self.recording else None
            nominal = route(self.mode, feedback, learned, initial)
            if self.recording:
                self.feedback_nominal = feedback
                self.initial_nominal = route(self.mode, feedback, initial, initial)
            mean = torch.cat((mean[:, :12], nominal), 1)
        return super().protected_mean(mean, adjust, obs)


def prepare(n, seed, training):
    env, alg, cfg = build(n, seed, "C", training,
                          actor_class="harbor.teacher22.authority_model:Authority22")
    actor = alg.get_policy()
    # Static anchor for B and same-state shadow controls. Never in the optimizer.
    actor.reference = copy.deepcopy(actor.planner).requires_grad_(False)
    return env, alg, cfg


def wheel_commands(env, action, adjust):
    safe = protect_chassis(action.clamp(-1, 1), adjust)
    alt = SimpleNamespace(targets=torch.empty_like(env.p.targets), ctrl=torch.empty_like(env.p.ctrl[:, :2]))
    Physics.command(alt, *action_targets(safe, env.ready, env.p.limits))
    return alt.ctrl


class MeasureDrive:
    """Restore only the nominal planner command, retaining all other live actions."""
    def __init__(self, env, actor):
        self.env = env
        self.actor = actor
        actor.recording = True
        self.trace = []

    def __getattr__(self, key):
        return getattr(self.env, key)

    def step(self, action):
        obs = self.env.get_observations()
        actor = self.actor
        adjust = obs["grasp_adjust"]
        carry = obs["context"][:, 4:5].clone()

        def alternative(nominal):
            cmd = torch.cat((action[:, :12], nominal+actor.raw_delta), 1)
            return wheel_commands(self.env, protect_chassis(cmd, adjust), adjust)

        original = alternative(actor.initial_nominal)
        baseline = alternative(actor.feedback_nominal)
        check = wheel_commands(self.env, action, adjust)
        result = self.env.step(action)
        live = self.p.ctrl[:, :2]
        self.trace.append(torch.cat((live-original, live-baseline, carry, live-check), 1))
        return result
