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
