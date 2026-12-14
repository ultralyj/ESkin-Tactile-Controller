"""v2.2.5. PPO on raw two-dimensional samples, masked at the policy loss."""
import hashlib
import math

import torch

from harbor.pointgoal.environment import _sample_cases
from tacdex.cloud import score_template, transform
from tacdex.objects import sample_surface
from .edge_control import OLD_DIM, Residual, network

LR = .00005
GAMMA, LAM, CLIP, ENTROPY = .995, .97, .2, .001


def digest(tensors):
    h = hashlib.sha256()
    for item in tensors:
        h.update(item.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Schedule:
    """Each episode index gets an independent table indexed by world and age."""
    def __init__(self, env, seed):
        self.env, self.seed = env, seed
        self.original = env.reset
        self.episode = torch.full_like(env.ids, -1)
        self.task = torch.zeros_like(env.ids)
        self.banks, self.hashes = {}, {}
        self.noise = env.p.q.new_empty((env.num_envs, env.max_episode_length, 2))
        if env.cfg["randomize"]:
            raise ValueError("Unexpected physics randomization")
        env.reset = self.reset
        self.reset(env.ids)
        env.rng.manual_seed(seed + 20_000_000)

    def create(self, index):
        env = self.env
        rng = torch.Generator(device=env.device).manual_seed(self.seed + 100_000_000 * index)
        u = torch.rand(env.num_envs, device=env.device, generator=rng)
        task = (u >= .15).long() + (u >= .85).long()
        cases = _sample_cases(task, "box", rng, "train")
        size, _, _, goal, rot = cases
        template = score_template(size, rng)
        target = transform(sample_surface("box", size, generator=rng), goal, rot)
        noise = torch.randn(self.noise.shape, device=env.device, generator=rng)
        self.banks[index] = (task, *cases, template, target, noise)
        self.hashes[str(index)] = digest(self.banks[index])

    @torch.inference_mode()
    def reset(self, ids):
        env = self.env
        self.episode[ids] += 1
        # The common point-cloud stream advances once per control step, never
        # during reset. Scene, goal, template and noise don't depend on peers.
        saved = env.rng.get_state()
        for index in self.episode[ids].unique().tolist():
            if index not in self.banks:
                self.create(index)
            group = ids[self.episode[ids] == index]
            task, *cases, template, target, noise = [t[group] for t in self.banks[index]]
            self.original(group, cases)
            self.task[group], self.noise[group] = task, noise
            env.template[group] = template
            env._set_goal(group, target, cases[3], cases[4])
        env.rng.set_state(saved)

    def sample(self):
        return self.noise[self.env.ids, self.env.episode_length_buf]


def log_prob(raw, mean, log_std):
    z = (raw - mean) / log_std.exp()
    return (-.5 * (z.square() + math.log(2*math.pi)) - log_std).sum(1)


def advantage(rewards, done, values, bootstrap):
    gae = torch.zeros_like(bootstrap)
    adv = torch.empty_like(values)
    for i in reversed(range(len(values))):
        live = (~done[i]).float()
        delta = rewards[i] + GAMMA * live * bootstrap - values[i]
        gae = delta + GAMMA * LAM * live * gae
        adv[i] = gae
        bootstrap = values[i]
    return adv


class Learner:
    def __init__(self, device, seed):
        torch.manual_seed(seed)
        self.policy = Residual().to(device)
        self.value = network(OLD_DIM, 1).to(device)
        self.actor_opt = torch.optim.Adam(self.policy.parameters(), lr=LR)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=LR)
        self.rng = torch.Generator(device=device).manual_seed(seed + 1)
        self.actor_steps = self.value_steps = 0

    def critic(self, x):
        return self.value(x[:, :OLD_DIM]).flatten()

    def update(self, batch, bootstrap):
        x, raw, old, opened, values, rewards, done = batch
        adv = advantage(rewards, done, values, bootstrap)
        targets = (adv + values).flatten()
        x, raw = x.flatten(0, 1), raw.flatten(0, 1)
        old, adv, opened = old.flatten(), adv.flatten(), opened.flatten()
        with torch.no_grad():
            replay = log_prob(raw, self.policy(x), self.policy.log_std)
            replay_error = (replay-old).abs().max().item()
            if not replay_error <= 1e-4:
                raise RuntimeError(f"PPO replay mismatch {replay_error}")
            mask = opened.float()
            n = mask.sum().clamp_min(1.)
            centered = adv - (adv*mask).sum()/n
            adv = centered / (((centered.square()*mask).sum()/n).sqrt()+1e-8)
        norms, losses = [], []
        before = self.actor_steps
        for _ in range(3):
            perm = torch.randperm(len(x), generator=self.rng, device=x.device)
            for ids in perm.chunk(3):
                pred = self.critic(x[ids])
                loss = (pred - targets[ids]).square().mean()
                self.value_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value.parameters(), 1.)
                self.value_opt.step()
                self.value_steps += 1
                losses.append(loss.detach())
                active = ids[opened[ids]]
                if not len(active):
                    continue
                p = self.policy
                lp = log_prob(raw[active], p(x[active]), p.log_std)
                ratio = (lp - old[active]).exp()
                a = adv[active]
                clipped = ratio.clamp(1-CLIP, 1+CLIP) * a
                obj = -torch.minimum(ratio*a, clipped).mean() - ENTROPY*p.log_std.sum()
                self.actor_opt.zero_grad(set_to_none=True)
                obj.backward()
                norms.append(p.mean[-1].weight.grad.norm().detach())
                torch.nn.utils.clip_grad_norm_(p.parameters(), 1.)
                self.actor_opt.step()
                self.actor_steps += 1
        return dict(replay_error=replay_error, actor_steps=self.actor_steps,
                    skipped=9-(self.actor_steps-before), critic_steps=self.value_steps,
                    grad=max(torch.stack(norms).tolist(), default=0.) if norms else 0.,
                    value_loss=float(torch.stack(losses).mean()))

    def state(self):
        return dict(policy=self.policy.state_dict(), critic=self.value.state_dict(),
                    actor_opt=self.actor_opt.state_dict(), value_opt=self.value_opt.state_dict(),
                    actor_steps=self.actor_steps, critic_steps=self.value_steps, rng=self.rng.get_state())
