"""PointGoal v2.2. Zero-change teacher initialization and nested ablations."""
import copy

import torch
from torch import nn

from harbor.phase1.engine import TeacherModel, algorithm, new_config, seed_all
from harbor.pointgoal.core import PARENT, STARTS, load, sha
from harbor.pointgoal.environment import PointEnv
from tacdex.cartesian import CartesianModel
from .signals import EXTRA_DIM, extended, transport_bonus


class TeacherEnv(PointEnv):
    bonus = False

    def get_observations(self):
        obs = super().get_observations()
        if "physical" not in obs:
            obs["physical"] = extended(self, obs)
            if obs["physical"].shape != (self.num_envs, EXTRA_DIM):
                raise RuntimeError("Unexpected privileged observation shape")
        return obs

    @torch.inference_mode()
    def step(self, actions):
        prev = self.prev_error.clone()
        obs, reward, done, extra = super().step(actions)
        if self.bonus:
            # Auto-reset rows already contain the next episode's observations.
            bonus = transport_bonus(self, extra["metrics"], prev).masked_fill(done, 0.)
            reward = reward + bonus
            self.support_stats += torch.stack(((bonus != 0).sum(), bonus.sum(), bonus.abs().sum()))
        return obs, reward, done, extra


class Teacher22(TeacherModel):
    def __init__(self, *args, variant, **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = variant
        self.physical = nn.Linear(EXTRA_DIM, self.obs_dim, bias=False)
        nn.init.zeros_(self.physical.weight)
        if self.distribution is not None:
            self.arm = nn.Linear(self.obs_dim, 12)
            nn.init.zeros_(self.arm.weight)
            nn.init.zeros_(self.arm.bias)

    def get_latent(self, obs, *args, **kwargs):
        latent = super().get_latent(obs, *args, **kwargs)
        if self.variant != "A":
            latent = latent + self.physical(obs["physical"])
        return latent

    def protected_mean(self, mean, adjust, obs):
        if self.variant in ("C", "D"):
            delta = .010 * self.arm(self.get_latent(obs)).tanh()
            mean = torch.cat((mean[:, :12] + delta, mean[:, 12:]), 1)
        return super().protected_mean(mean, adjust, obs)


def build(n, seed, variant, training, *, actor_class=None, env_class=TeacherEnv):
    if variant not in ("A", "B", "C", "D") or STARTS.get(sha(PARENT)) != 35:
        raise ValueError("Invalid teacher configuration")
    src = load(PARENT)
    seed_all(seed)
    env = env_class(n, seed, src["config"], training=training)
    env.bonus = training and variant == "D"
    env.support_stats = torch.zeros(3, device=env.device)
    cfg = new_config(src, n, seed, "D")["ppo"]
    for part in ("actor", "critic"):
        cfg[part].update(class_name="harbor.teacher22.model:Teacher22", variant=variant)
    if actor_class is not None:
        cfg["actor"]["class_name"] = actor_class
    alg = algorithm(env, cfg)
    actor = alg.get_policy()
    original = src["algorithm"]
    for part, model in (("actor", actor), ("critic", alg.critic)):
        missing, extra = model.load_state_dict(original[part + "_state_dict"], strict=False)
        expected = {"truth_adapter.weight", "physical.weight"}
        if part == "actor":
            expected.update({"drive.weight", "drive.bias", "arm.weight", "arm.bias"})
        if extra or set(missing) != expected:
            raise ValueError(f"Checkpoint mismatch: {missing} / {extra}")
    obs = env.get_observations()
    old = copy.deepcopy(src["config"]["ppo"])
    old["actor"].pop("class_name")
    reference = CartesianModel(obs, old["obs_groups"], "actor", env.num_actions,
                               **old["actor"]).to(env.device)
    reference.load_state_dict(original["actor_state_dict"], strict=True)
    with torch.inference_mode():
        torch.testing.assert_close(actor(obs), reference(obs), atol=1e-6, rtol=0)
        torch.testing.assert_close(actor.scale, actor.scale.new_tensor([.0025]*12 + [0.]*2))
    if any(p.requires_grad for p in actor.planner.parameters()):
        raise RuntimeError("Expected a frozen planner")
    seed_all(seed)
    return env, alg, cfg
