"""将不同碰撞拓扑的固定比例世界合并成一个 PPO 批次。"""

import torch
from .env import BoxEnv
from .objects import KINDS


class MixedEnv:
    """每次 rollout 同时采样箱、圆桶和球；三类物体共享 actor、critic 和优化器。"""

    num_actions = 14

    def __init__(self, n, seed, adaptive=False, transport_domain=False, **kwargs):
        if n < 4:
            raise ValueError("混合训练至少需要四个世界")
        kinds = KINDS[:2] if transport_domain else KINDS[:3]
        portion = n // 4
        sizes = [n - (len(kinds) - 1) * portion] + [portion] * (len(kinds) - 1)
        self.shards = []
        for count, kind in zip(sizes, kinds):
            env = BoxEnv(
                count,
                seed,
                kind=kind,
                primitives=True,
                randomize=True,
                adaptive=adaptive,
                transport_domain=transport_domain,
                **kwargs,
            )
            env.terminate_on_success = False
            self.shards.append(env)
        # 构造每个 Warp 图时创建独立流。后续采样及 PPO 共用最后一个流。
        torch.cuda.synchronize()
        self.sizes = sizes
        self.num_envs = n
        self.device = self.shards[0].device
        self.geometry = self.shards[0].geometry
        self.cfg = dict(
            self.shards[0].cfg,
            kind="mixed",
            shard_sizes=sizes,
            shard_kinds=kinds,
            mass_scale_range=[0.65, 1.45],
            object_friction_range=[[0.55, 1.25], [0.002, 0.010], [0.00005, 0.00035]],
            actuator_slew_scale_range=[0.85, 1.15],
        )

    def get_observations(self):
        """合并各类物体的点云与本体观测，首维是世界编号。"""
        return torch.cat([env.get_observations() for env in self.shards], 0)

    def step(self, action):
        """执行 [B,14] 归一化动作，在同一全局世界顺序上返回 PPO 转移。"""
        batches = [
            env.step(act) for env, act in zip(self.shards, action.split(self.sizes))
        ]
        obs, reward, done, logs = zip(*batches)
        extra = {
            "time_outs": torch.cat([v["time_outs"] for v in logs]),
            "metrics": {
                k: torch.cat([v["metrics"][k] for v in logs])
                for k in logs[0]["metrics"]
            },
        }
        episodes = [v["episodes"] for v in logs if "episodes" in v]
        if episodes:
            extra["episodes"] = {
                k: torch.cat([v[k] for v in episodes]) for k in episodes[0]
            }
        return torch.cat(obs), torch.cat(reward), torch.cat(done), extra
