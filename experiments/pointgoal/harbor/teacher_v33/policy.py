"""PointGoal 3.3. One bounded support intervention per trial on frozen 303-F."""
import torch
from torch import nn
from harbor.teacher_review_v31.control import Control31, AUDIT_NAMES as BASE_AUDIT, arm_command
from harbor.teacher22.authority_model import wheel_commands
from tacdex.cartesian import protect_chassis

AUDIT_NAMES = BASE_AUDIT + ("arm_request",)
# Horizon includes the slew-limited return to zero at 50 Hz.
ACTIONS = (("F", 5), ("squeeze", 35), ("lift", 45), ("level", 45),
           ("anti_slip", 60), ("balanced_turn", 75))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(320, 96), nn.Tanh(), nn.Linear(96, 64), nn.Tanh())
        self.actor = nn.Linear(64, len(ACTIONS))
        self.critic = nn.Linear(64, 1)
        with torch.no_grad():
            self.actor.bias.zero_()
            self.actor.bias[0] = 2.5

    def forward(self, history):
        h = self.encoder(history.flatten(-2))
        return self.actor(h), self.critic(h).squeeze(-1)


class Control32(Control31):
    """Keep the v3.2 caller contract. Only the intervention head is trainable."""
    def __init__(self, env, actor, mode="F", policy=None):
        super().__init__(env, actor, mode, policy)
        self.history = self.state.new_zeros((env.num_envs, 20, 16))
        self.left = torch.zeros_like(env.ids)
        self.choice = torch.zeros_like(env.ids)
        self.used = torch.zeros_like(self.air)
        self.duration = env.ids.new_tensor([n for _, n in ACTIONS])
        self.audit = self.state.new_zeros((env.num_envs, len(AUDIT_NAMES)))

    def features(self, obs):
        super().features(obs)
        a, geo = obs["grasp_adjust"], obs["geometry"]
        tip = obs["kinematics"][:, :6].reshape(-1, 2, 3)
        self.carry = a[:, 20].bool()
        self.air = obs["cloud"][:, 1, :, 2].amin(1) + .25 > .055
        self.loaded = obs["supported"][:, 0].bool()
        # Both forearms bearing weight above 5 cm suffices even before carry.
        self.ready_mask = self.air & self.loaded & ~self.used & (self.left == 0)

        # Cloud geometry provides the three axis projectors. Use the most
        # vertical normal and its horizontal slope along the right-to-left line.
        axes = geo[:, 6:24].reshape(-1, 3, 6)
        vertical = axes[:, :, 2].argmax(1)
        up = axes[self.env.ids, vertical]
        span = nn.functional.normalize(tip[:, 0, :2] - tip[:, 1, :2], dim=1)
        self.tilt = ((up[:, 4:6] * span).sum(1) / up[:, 2].clamp_min(.5)).clamp(-.5, .5)
        # Cloud origin is 0.25 m below the nominal absolute height of the tips.
        z = geo[:, 2] + .25 - tip[:, :, 2].mean(1)
        old = self.history[:, -5]
        # Positive slip means box height fell relative to the forearms in 100 ms.
        self.slip = torch.where(old[:, 15] > 0, (old[:, 6] - z).clamp(-.04, .04), 0.)
        skin = obs["skin"]
        touch = skin[:, :42].reshape(-1, 2, 21).amax(2)
        fresh = (skin[:, 42] > 0) & (skin[:, 43] <= .1)
        touch = torch.where(fresh[:, None], touch, 0.)
        self.fade = torch.where(fresh & (old[:, 14] > 0),
                                (old[:, 9:11] - touch).amax(1).clamp(0, 1), 0.)
        x = torch.cat((geo[:, 33:36] - geo[:, :3], geo[:, :3], z[:, None],
                       self.slip[:, None] * 25, self.tilt[:, None] * 3, touch,
                       a[:, 18:20], a[:, 20:21], fresh[:, None], self.loaded[:, None]), 1)
        self.history = torch.cat((self.history[:, 1:], x[:, None]), 1)
        return self.history

    def _offsets(self):
        # SI targets for arm_command. Never command wrist flexion or roll.
        idx = self.choice
        risk = (self.slip / .012 + .3 * self.fade).clamp(0, 1)
        level = (.045 * self.tilt).clamp(-.005, .005)
        close = ((idx == 1) * .006 + (idx == 3) * .003 +
                 (idx == 4) * (.003 + .005 * risk) + (idx == 5) * (.004 + .003 * risk))
        lift = ((idx == 2) * .008 + (idx == 4) * (.003 + .007 * risk) +
                (idx == 5) * (.004 + .004 * risk))
        tilt = ((idx == 3) | (idx == 5)) * level
        zero = torch.zeros_like(close)
        return torch.stack((close, zero, lift, zero, tilt), 1)

    def act(self, obs, choices=None):
        if choices is not None:
            self.choice = torch.where(self.ready_mask, choices, self.choice)
            self.left = torch.where(self.ready_mask, self.duration[self.choice], self.left)
            self.used = self.used | (self.ready_mask & (self.choice != 0))
        self.loss = torch.where(self.loaded, 0, self.loss + 1)
        self.streak = torch.where(self.loaded, self.streak + 1, 0)
        self.left = torch.where((self.loss >= 5) | ~self.air, 0, self.left)
        active = (self.left > 0) & (self.choice != 0) & self.loaded
        prior = self.state
        goal = torch.where(active[:, None], self._offsets(), 0.)
        # Release also on a lost contact. Never abruptly drop residual preload.
        bound = (self.left - 1).clamp_min(0)[:, None] * self.rate
        target = goal.clamp(-bound, bound)
        self.state = prior + (target - prior).clamp(-self.rate, self.rate)
        self.rate_error = ((self.state - prior).abs() - self.rate).clamp_min(0).amax(1)
        self.arm_gate = (self.state != 0).any(1)
        self.drive_gate = active & (self.choice == 5) & self.carry
        self.gate = (self.arm_gate | self.drive_gate)[:, None]
        env = self.env
        sign = env.feedback.forearm_rotation[:, :, 2, 0].sign()
        arms, sat = arm_command(self.base[:, :12], obs["kinematics"], env.ready,
                                env.p.limits, sign, self.state)
        self.arm_request = (arms - self.base[:, :12]).abs().amax(1)
        self.saturated = sat | ((target - prior).abs() > self.rate).any(1)
        a = obs["grasp_adjust"]
        taper = (self.left.float() / 8).clamp(0, 1)
        yaw = self.nominal[:, 13] * (1 - .5 * taper * self.drive_gate)
        self.request = torch.stack((self.nominal[:, 12], yaw), 1)
        first = protect_chassis(torch.cat((self.nominal[:, :12], self.request), 1), a)
        self.first = torch.where(self.drive_gate[:, None], first[:, 12:], self.base[:, 12:])
        action = torch.cat((arms, self.first), 1)
        self.reference = protect_chassis(self.base.clamp(-1, 1), a)
        self.expected = protect_chassis(action.clamp(-1, 1), a)
        self.wheels = wheel_commands(env, action, a)
        self.f_wheels = wheel_commands(env, self.base, a)
        self.left = (self.left - 1).clamp_min(0)
        return action

    def after(self, actual, done):
        result = super().after(actual, done)
        self.audit = torch.cat((self.audit, self.arm_request[:, None]), 1)
        self.history = self.history.masked_fill(done[:, None, None], 0.)
        self.choice = self.choice.masked_fill(done, 0)
        self.left = self.left.masked_fill(done, 0)
        self.loss = self.loss.masked_fill(done, 0)
        self.streak = self.streak.masked_fill(done, 0)
        self.used = self.used & ~done
        return result
