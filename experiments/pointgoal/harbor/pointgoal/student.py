"""Point-goal Student v1.0. No planner, teacher state or privileged inputs."""

import torch
from torch import nn
from rsl_rl.algorithms import PPO

from tacdex.policy import CloudModel, ppo_config


HORIZON = 24
INPUTS = {"cloud": (2, 128, 6), "proprio": (47,), "skin": (44,)}


def validate_inputs(obs):
    if set(obs.keys()) != set(INPUTS):
        raise ValueError("Student requires only cloud, proprio and skin")
    n = obs["cloud"].shape[0]
    for key, shape in INPUTS.items():
        if obs[key].shape != (n, *shape):
            raise ValueError(f"Unexpected Student {key} shape: {obs[key].shape}")


class PointGoalModel(CloudModel):
    """Shared point encoder across both clouds, separate actor and critic weights."""

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        validate_inputs(obs)
        groups, width = super()._get_obs_dim(obs, obs_groups, obs_set)
        return groups, width + 44 + 3

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.distribution is not None:
            # Filled from the robot's static calibration once, saved with the policy.
            self.register_buffer("home", torch.zeros(12))
            self.register_buffer("limits", torch.tensor([[-1., 1.]] * 12))
            last = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
            nn.init.normal_(last.weight, std=0.002)
            nn.init.zeros_(last.bias)

    def get_latent(self, obs, masks=None, hidden_state=None):
        validate_inputs(obs)
        features = super().get_latent(obs)
        centers = obs["cloud"][..., :3].mean(-2)
        return torch.cat((features, centers[:, 1] - centers[:, 0], obs["skin"]), dim=1)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        out = self.mlp(self.get_latent(obs))
        if self.distribution is None:
            return out
        # This is the inverse of tacdex.model.action_targets for measured joint angles.
        q = obs["proprio"][:, :12] - self.home
        span = torch.where(q >= 0, self.limits[:, 1] - self.home, self.home - self.limits[:, 0])
        arms = (q / span + 0.5 * out[:, :12].tanh()).clamp(-1, 1)
        action = torch.cat((arms, out[:, 12:].tanh()), dim=1)
        if stochastic_output:
            self.distribution.update(action)
            return self.distribution.sample()
        return self.distribution.deterministic_output(action)


def student_config(n):
    cfg = ppo_config(n)
    cfg["num_steps_per_env"] = HORIZON
    for role in ("actor", "critic"):
        cfg[role]["class_name"] = f"{__name__}:PointGoalModel"
        cfg["obs_groups"][role] = list(INPUTS)
    cfg["actor"]["distribution_cfg"].update(init_std=0.012, std_range=[0.004, 0.05])
    cfg["algorithm"].update(learning_rate=5e-5, desired_kl=0.012, entropy_coef=0.001,
                            num_learning_epochs=2)
    return cfg


def new_student(env, seed):
    torch.manual_seed(seed)
    obs = env.get_observations()
    validate_inputs(obs)
    if env.num_actions != 14:
        raise ValueError("Expected two six-axis arms and two base commands")
    alg = PPO.construct_algorithm(obs, env, student_config(env.num_envs), env.device)
    actor = alg.get_policy()
    actor.home.copy_(env.ready)
    actor.limits.copy_(env.p.limits)
    if not ((actor.limits[:, 0] < actor.home) & (actor.home < actor.limits[:, 1])).all():
        raise ValueError("Invalid joint calibration")
    return alg
