"""Phase 1 v1.0. Common architecture, paired seeds and zero-change initialization."""

import copy
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from rsl_rl.algorithms import PPO

from tacdex.cartesian import CartesianModel, protect_chassis
from tacdex.env import BoxEnv
from tacdex.model import action_targets
from tacdex.physics import Physics
from .privileged import PRIV_DIM, privileged_features


BASE_SCALE = 0.02  # normalized, before clearance, slew and wheel limits
HORIZON = 24


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TeacherEnv(BoxEnv):
    def __init__(self, n, group, **kwargs):
        self.with_truth = group in ("C", "D")
        super().__init__(n, **kwargs)

    def get_observations(self):
        obs = super().get_observations()
        if "teacher" not in obs:
            obs["teacher"] = (privileged_features(self).clamp(-10, 10) if self.with_truth
                              else obs["proprio"].new_zeros((self.num_envs, PRIV_DIM)))
        return obs


class TeacherModel(CartesianModel):
    """Add an observation adapter and an independent bounded base head before protection."""

    def __init__(self, *args, phase_group, **kwargs):
        super().__init__(*args, **kwargs)
        self.truth_adapter = nn.Linear(PRIV_DIM, self.obs_dim, bias=False)
        nn.init.zeros_(self.truth_adapter.weight)
        self.use_truth = phase_group in ("C", "D")
        self.drive_scale = BASE_SCALE if phase_group in ("B", "D") else 0.
        if self.distribution is not None:
            self.drive = nn.Linear(self.obs_dim, 2)
            nn.init.zeros_(self.drive.weight)
            nn.init.zeros_(self.drive.bias)

    def get_latent(self, obs, *args, **kwargs):
        base = super().get_latent(obs, *args, **kwargs)
        return base + self.truth_adapter(obs["teacher"]) if self.use_truth else base

    def protected_mean(self, mean, adjust, obs):
        delta = self.drive_scale * self.drive(self.get_latent(obs)).tanh()
        command = torch.cat((mean[:, :12], mean[:, 12:] + delta), 1)
        result = protect_chassis(command, adjust)
        if torch.is_inference_mode_enabled():
            self.mean_delta = result[:, 12:] - protect_chassis(mean, adjust)[:, 12:]
            self.raw_delta = delta
        return result


def wheel_effect(env, sampled, actor):
    """Compare same-noise samples using the actual final limiter on scratch buffers."""
    adjust = env.get_observations()["grasp_adjust"]
    neutral = sampled.clone()
    neutral[:, 12:] -= actor.mean_delta

    def wheels(a):
        safe = protect_chassis(a.clamp(-1, 1), adjust)
        shadow = SimpleNamespace(targets=torch.empty_like(env.p.targets),
                                 ctrl=torch.empty_like(env.p.ctrl[:, :2]))
        Physics.command(shadow, *action_targets(safe, env.ready, env.p.limits))
        return shadow.ctrl

    return (wheels(sampled) - wheels(neutral)).abs().amax(1) > 1e-5


def make_env(config, n, seed, group, training):
    e = config["env"]
    if (e["geometry"] != "cartesian" or not e["armor_profile"] or
            not e["grasp_profile"] or e["kind"] != "box" or e["adaptive"] or
            e["randomize"] or e["robot_model"] != "ESkin_robot_skin_box_v1"):
        raise ValueError("Unexpected starting environment")
    env = TeacherEnv(n, group, seed=seed, auto_reset=training, geometry="cartesian",
                     alignment_reward=True, grasp_reward=training, monitor_contacts=True,
                     grasp_profile=e["grasp_profile"], armor_profile=e["armor_profile"])
    env.terminate_on_success = not training
    env.cfg["terminate_on_success"] = not training
    if env.cfg["robot_model"] != e["robot_model"]:
        raise ValueError("Unexpected robot")
    return env


def new_config(src, n, seed, group):
    cfg = copy.deepcopy(src["config"]["ppo"])
    if cfg["num_steps_per_env"] != HORIZON:
        raise ValueError("Unexpected PPO horizon")
    for role in ("actor", "critic"):
        cfg[role].update(class_name="phase1.engine:TeacherModel", phase_group=group)
    cfg["algorithm"]["num_mini_batches"] = max(1, n * HORIZON // 512)
    return dict(ppo=cfg, num_envs=n, seed=seed, control_hz=50)


def algorithm(env, cfg):
    return PPO.construct_algorithm(env.get_observations(), env, copy.deepcopy(cfg), env.device)


def initialize(alg, src, env):
    """Preserve actor/critic weights. All four groups start with fresh Adam moments."""
    original = src["algorithm"]
    for key, model in (("actor", alg.get_policy()), ("critic", alg.critic)):
        weights = original[key + "_state_dict"]
        missing, extra = model.load_state_dict(weights, strict=False)
        expected = {"truth_adapter.weight"}
        if key == "actor":
            expected.update({"drive.weight", "drive.bias"})
        if extra or set(missing) != expected:
            raise ValueError(f"Checkpoint mismatch: {missing} / {extra}")
    actor = alg.get_policy()
    if not (torch.allclose(actor.scale[:12], actor.scale.new_full((12,), .0025))
            and torch.count_nonzero(actor.scale[12:]) == 0):
        raise ValueError(f"Unexpected parent residual scale {actor.scale}")
    obs = env.get_observations()
    cfg = copy.deepcopy(src["config"]["ppo"])
    cfg["actor"].pop("class_name")
    reference = CartesianModel(obs, cfg["obs_groups"], "actor", env.num_actions,
                               **cfg["actor"]).to(env.device)
    reference.load_state_dict(original["actor_state_dict"], strict=True)
    with torch.inference_mode():
        torch.testing.assert_close(actor(obs), reference(obs), atol=1e-6, rtol=0)
    if any(p.requires_grad for p in actor.planner.parameters()):
        raise RuntimeError("Planner must remain frozen")


def build_eval(state, n, seed):
    seed_all(seed)
    group = state["phase1"]["group"]
    cfg = state["config"]
    env = make_env(cfg, n, seed, group, False)
    alg = algorithm(env, cfg["ppo"])
    alg.load(state["algorithm"], load_cfg=dict(actor=True, critic=True, optimizer=False,
                                               iteration=False), strict=True)
    alg.eval_mode()
    return env, alg
