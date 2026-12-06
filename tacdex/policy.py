"""以共享 PointNet 编码无序点云的 rsl_rl actor/critic。"""

import torch
from torch import nn
from rsl_rl.models import MLPModel


class CloudModel(MLPModel):
    """编码每个点的底盘系位置和最近邻对数位移，融合本体感知。"""

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        return obs_groups[obs_set], obs["proprio"].shape[1] + 2 * 2 * 32

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.encoder = nn.Sequential(
            nn.Linear(6, 32), nn.ELU(), nn.Linear(32, 32), nn.ELU()
        )

    def get_latent(self, obs, masks=None, hidden_state=None):
        """返回两云各自的最大池化、平均池化与本体状态。"""
        feats = self.encoder(obs["cloud"])
        return torch.cat(
            (feats.amax(-2).flatten(1), feats.mean(-2).flatten(1), obs["proprio"]), 1
        )


def ppo_config(n):
    """生成单种子对比所用的 PPO 配置，同一小批量大小用于各档并行度。"""
    model = dict(
        class_name="tacdex.policy:CloudModel", hidden_dims=[192, 128], activation="elu"
    )
    return dict(
        num_steps_per_env=24,
        multi_gpu=None,
        obs_groups=dict(actor=["cloud", "proprio"], critic=["cloud", "proprio"]),
        actor=dict(
            **model,
            distribution_cfg=dict(
                class_name="rsl_rl.modules.distribution:GaussianDistribution",
                init_std=0.25,
                std_type="log",
                std_range=[0.08, 0.65],
            ),
        ),
        critic=model.copy(),
        algorithm=dict(
            class_name="rsl_rl.algorithms:PPO",
            learning_rate=0.0003,
            gamma=0.995,
            lam=0.97,
            clip_param=0.2,
            entropy_coef=0.003,
            num_learning_epochs=3,
            num_mini_batches=max(1, n * 24 // 512),
            desired_kl=0.016,
        ),
    )


class CarryModel(MLPModel):
    """长方体策略，使用点云形状、本体感知和测量关节位置的残差参数化。"""

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        return obs_groups[obs_set], obs["geometry"].shape[1] + obs["proprio"].shape[1]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 与环境的绝对目标角归一化一致；输出依旧是每个关节的绝对指令。
        self.register_buffer(
            "home",
            torch.tensor(
                [-0.55, -1.3, -1.0, 0.0, 0.0, 0.0, 0.55, -1.3, -1.0, 0.0, 0.0, 0.0]
            ),
        )
        self.register_buffer(
            "upper", torch.tensor([3.107, 3.107, 2.531, 3.107, 3.107, 6.28] * 2)
        )
        self.register_buffer(
            "lower", torch.tensor([-3.107, -3.107, -3.107, -3.107, -3.107, -6.28] * 2)
        )

    def get_latent(self, obs, masks=None, hidden_state=None):
        """合并由当前观测得到的张量，不需要示教器参与推理。"""
        return torch.cat((obs["geometry"], obs["proprio"]), dim=1)

    def mean_action(self, features):
        """由紧凑的无特权特征映射到 14 维控制指令。"""
        q = features[:, -47:-35] - self.home
        absolute = q / torch.where(
            q >= 0, self.upper - self.home, self.home - self.lower
        )
        delta = self.mlp(features)
        return torch.cat((absolute + delta[:, :12], delta[:, 12:]), dim=1)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        latent = self.get_latent(obs)
        if self.distribution is None:
            return self.mlp(latent)
        output = self.mean_action(latent)
        if stochastic_output:
            self.distribution.update(output)
            return self.distribution.sample()
        return self.distribution.deterministic_output(output)


class FeedbackModel(MLPModel):
    """点云几何反馈上的残差 PPO，输出完整的 14 维绝对指令。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.distribution is not None:
            final = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
        self.register_buffer("scale", torch.tensor([0.04] * 12 + [0.12, 0.12]))

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        output = self.mlp(self.get_latent(obs))
        if self.distribution is None:
            return output
        mean = obs["reference"] + self.scale * output.tanh()
        if stochastic_output:
            self.distribution.update(mean)
            return self.distribution.sample()
        return self.distribution.deterministic_output(mean)


class AnchoredCarryModel(CarryModel):
    """在固定的神经网络示教先验上学习有界关节和底盘修正。"""

    def __init__(self, *args, **kwargs):
        import copy

        super().__init__(*args, **kwargs)
        self.base_mlp = copy.deepcopy(self.mlp).requires_grad_(False)
        final = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        self.register_buffer(
            "correction_limit", torch.tensor([0.075] * 12 + [0.25, 0.25])
        )

    def mean_action(self, features):
        q = features[:, -47:-35] - self.home
        angles = q / torch.where(q >= 0, self.upper - self.home, self.home - self.lower)
        prior = self.base_mlp(features)
        prior = torch.cat((prior[:, :12] + angles, prior[:, 12:]), 1)
        return prior + self.correction_limit * self.mlp(features).tanh()
