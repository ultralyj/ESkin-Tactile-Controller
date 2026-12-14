"""PointGoal v2.2.3. Feedback only (F) or both learned corrections under load (G)."""
import copy

import torch

from tacdex.cartesian import protect_chassis
from tacdex.objects import support_height
from .authority_model import Authority22
from .model import TeacherEnv, build


def supported(impulse_ns, clearance_m, age):
    # Same definition as pointgoal.evaluation._score. Use the last completed
    # interval, never a planner phase bit or an episode-latched lift event.
    arms = impulse_ns[:, :2] + impulse_ns[:, 2:4]
    dual = (arms[:, :, 0] > 2e-5).all(1) & (arms[:, :, 1] > 0).all(1)
    return (dual & (clearance_m > .05) & (age > 0))[:, None]


class LoadedEnv(TeacherEnv):
    def get_observations(self):
        obs = super().get_observations()
        if "supported" not in obs:
            p = self.p
            height = p.pos[:, p.box, 2] - support_height("box", self.size, p.rot[:, p.box])
            obs["supported"] = supported(p.armor.tensor, height, self.episode_length_buf)
        return obs


def select_base(action, feedback, gate):
    return torch.cat((action[:, :12], torch.where(gate, action[:, 12:], feedback)), 1)


class LoadedTeacher(Authority22):
    mode = "A"  # Parent initialization check before the anchor is available.
    condition = "G"

    def protected_mean(self, mean, adjust, obs):
        if self.mode == "A" and not hasattr(self, "reference"):
            return super().protected_mean(mean, adjust, obs)
        if self.condition not in ("F", "G") or self.mode != "B" or adjust.shape[1] != 23:
            raise ValueError("Expected the full PointGoal feedback controller")
        # mean already includes approach, docking, carry and armor alignment.
        # Parent residual scale is zero on the chassis. Retain identical arm
        # outputs and protection, masking both extra heads even in PPO replay.
        feedback = protect_chassis(mean, adjust)[:, 12:]
        candidate = super().protected_mean(mean, adjust, obs)
        gate = obs["supported"].bool() & (self.condition == "G")
        if torch.is_inference_mode_enabled():
            self.feedback = feedback
            self.gate = gate
        return select_base(candidate, feedback, gate)


class Rollout:
    """Filter exploration at the actuator boundary, leaving PPO samples intact."""
    def __init__(self, env, actor):
        self.env, self.actor = env, actor
        self.counts = torch.zeros(3, device=env.device, dtype=torch.long)

    def __getattr__(self, key):
        return getattr(self.env, key)

    def step(self, action):
        actor = self.actor
        obs = self.env.get_observations()
        sent = select_base(action, actor.feedback, actor.gate)
        reference = protect_chassis(torch.cat((action[:, :12], actor.feedback), 1).clamp(-1, 1),
                                    obs["grasp_adjust"])[:, 12:]
        result = self.env.step(sent)
        actual = result[3]["metrics"]["applied_action"][:, 12:]
        violation = (~actor.gate & (actual != reference)).any(1)
        self.counts += torch.stack((obs["supported"].sum(), actor.gate.sum(), violation.sum()))
        return result


def prepare(n, seed, training, condition):
    env, alg, cfg = build(n, seed, "C", training, env_class=LoadedEnv,
                          actor_class="harbor.teacher22.loaded_model:LoadedTeacher")
    actor = alg.get_policy()
    actor.reference = copy.deepcopy(actor.planner).requires_grad_(False)
    actor.mode = "B"
    actor.condition = condition
    return Rollout(env, actor) if training else env, alg, cfg
