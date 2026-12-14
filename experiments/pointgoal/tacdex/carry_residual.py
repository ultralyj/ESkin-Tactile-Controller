"""Train bounded arm corrections on complete native single-box rollouts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


FORMAT = "tacdex-single-box-residual-v1"
ARMS = 12


def vector(value):
    result = np.asarray(value, dtype=np.float32)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError("Expected a finite one-dimensional sensor vector")
    return result


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ResidualPolicy(nn.Module):
    """Identical architecture for matched visual and skin experiments."""

    def __init__(self, visual_dim, skin_dim, mask_skin=False):
        super().__init__()
        self.visual_dim = visual_dim
        self.skin_dim = skin_dim
        self.mask_skin = mask_skin
        self.visual_encoder = nn.Sequential(nn.Linear(visual_dim, 64), nn.Tanh())
        self.skin_encoder = nn.Sequential(nn.Linear(skin_dim, 64), nn.Tanh())
        self.trunk = nn.Sequential(nn.Linear(128, 64), nn.Tanh())
        self.mean = nn.Linear(64, ARMS)
        self.value = nn.Linear(64, 1)
        self.log_std = nn.Parameter(torch.full((ARMS,), -1.4))
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)

    def pack(self, obs, mask_skin=False):
        visual, skin = vector(obs["visual"]), vector(obs["skin"])
        if (visual.size, skin.size) != (self.visual_dim, self.skin_dim):
            raise ValueError("Sensor layout differs from the training layout")
        if self.mask_skin or mask_skin:
            skin = np.zeros_like(skin)
        return torch.as_tensor(np.concatenate((visual, skin)), device=self.mean.weight.device)

    def forward(self, packed):
        visual, skin = packed.split([self.visual_dim, self.skin_dim], dim=-1)
        if self.mask_skin:
            skin = torch.zeros_like(skin)
        feature = self.trunk(torch.cat((self.visual_encoder(visual), self.skin_encoder(skin)), -1))
        return Normal(self.mean(feature), self.log_std.clamp(-4, 0).exp()), self.value(feature).squeeze(-1)

    @torch.inference_mode()
    def act(self, obs, mask_skin=False):
        distribution, _ = self(self.pack(obs, mask_skin))
        return distribution.mean.tanh().cpu().numpy().copy()

    @classmethod
    def load(cls, path, device="cpu", checkpoint=None):
        """Load a frozen residual; optionally verify its base deployment file."""
        state = read_state(path, device)
        if checkpoint is not None and file_digest(checkpoint) != state["base_sha256"]:
            raise ValueError("Residual and base deployment do not match")
        policy = cls(**state["layout"]).to(device)
        policy.load_state_dict(state["policy"])
        return policy.eval()


def read_state(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if state["format"] != FORMAT:
        raise ValueError("Unsupported residual checkpoint")
    return state


def store(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def advantages(reward, value, next_value, terminated, ended, gamma=.99, lam=.95):
    """Timeouts bootstrap the last observation, and resets interrupt the GAE trace."""
    delta = reward + gamma * (~terminated) * next_value - value
    result = torch.empty_like(delta)
    carry = 0.0
    for i in reversed(range(len(delta))):
        carry = delta[i] + gamma * lam * (~ended[i]) * carry
        result[i] = carry
    return result


def train(env, checkpoint, out, seed=42, updates=1, rollout_steps=2048,
          epochs=4, minibatch=128, mask_skin=False, device="cpu", resume=None):
    """Continue a frozen base controller; env consumes 12 normalized residuals.

    A resumed run starts a fresh episode in a new output directory. Set the
    same experiment seed and masking mode as its parent checkpoint.
    """
    if min(updates, rollout_steps, epochs, minibatch) < 1 or seed < 0:
        raise ValueError("Training sizes must be positive and the seed nonnegative")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    digest = file_digest(checkpoint)
    state = read_state(resume, device) if resume else None
    episode = state["next_episode"] if state else 0
    obs = env.reset(seed=seed + episode)
    episode += 1
    layout = dict(visual_dim=vector(obs["visual"]).size, skin_dim=vector(obs["skin"]).size,
                  mask_skin=mask_skin)
    policy = ResidualPolicy(**layout).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    if state:
        if (state["layout"], state["base_sha256"], state["seed"]) != (layout, digest, seed):
            raise ValueError("Resume requires the same base, sensor layout, seed and mask")
        policy.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"].cpu())
        if torch.device(device).type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device=device)
    first = state["iteration"] if state else 0
    steps = state["environment_steps"] if state else 0
    config = dict(format=FORMAT, layout=layout, base_sha256=digest, seed=seed,
                  rollout_steps=rollout_steps, epochs=epochs, minibatch=minibatch,
                  checkpoint=str(checkpoint), resume=str(resume) if resume else None)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for iteration in range(first + 1, first + updates + 1):
        packed, latent, log_prob, values, bootstrap = [], [], [], [], []
        rewards, terminated, ended = [], [], []
        with torch.no_grad():
            for _ in range(rollout_steps):
                current = policy.pack(obs)
                distribution, value = policy(current)
                z = distribution.sample()
                next_obs, reward, terminal, timeout, _ = env.step(z.tanh().cpu().numpy())
                finished = bool(terminal or timeout)
                # Log densities are evaluated at the sampled pre-tanh variable.
                # The common tanh Jacobian cancels from the PPO likelihood ratio.
                packed.append(current)
                latent.append(z)
                log_prob.append(distribution.log_prob(z).sum())
                values.append(value)
                bootstrap.append(policy(policy.pack(next_obs))[1])
                rewards.append(float(reward))
                terminated.append(bool(terminal))
                ended.append(finished)
                obs = next_obs
                if finished:
                    obs = env.reset(seed=seed + episode)
                    episode += 1
        x, z, old_log, old_value, next_value = map(torch.stack, (packed, latent, log_prob, values, bootstrap))
        r = torch.tensor(rewards, device=device)
        if not torch.isfinite(r).all():
            raise ValueError("Simulation returned nonfinite rewards")
        adv = advantages(r, old_value, next_value, torch.tensor(terminated, device=device),
                         torch.tensor(ended, device=device))
        returns = old_value + adv
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        for _ in range(epochs):
            for idx in torch.randperm(rollout_steps, device=device).split(minibatch):
                dist, prediction = policy(x[idx])
                ratio = (dist.log_prob(z[idx]).sum(-1) - old_log[idx]).exp()
                gain = torch.minimum(ratio * adv[idx], ratio.clamp(.8, 1.2) * adv[idx])
                loss = -gain.mean() + .5 * (returns[idx] - prediction).square().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), .5, error_if_nonfinite=True)
                optimizer.step()
        steps += rollout_steps
        metrics = dict(iteration=iteration, environment_steps=steps, episodes_ended=sum(ended),
                       mean_step_reward=float(r.mean()), loss=float(loss.detach()))
        snapshot = dict(format=FORMAT, layout=layout, seed=seed, base_sha256=digest,
                        iteration=iteration, environment_steps=steps, next_episode=episode,
                        optimizer=optimizer.state_dict(), policy=policy.state_dict(),
                        cpu_rng=torch.get_rng_state())
        if torch.device(device).type == "cuda":
            snapshot["cuda_rng"] = torch.cuda.get_rng_state(device=device)
        store(out / "residual.pt", snapshot)
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(metrics), file=stream)
        print(json.dumps(metrics), flush=True)
    return policy.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--updates", required=True, type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--minibatch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mask-skin", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    from .single_box import SingleBoxEnv

    env = SingleBoxEnv(checkpoint=args.checkpoint)
    try:
        train(env=env, **vars(args))
    finally:
        env.close()


if __name__ == "__main__":
    main()
