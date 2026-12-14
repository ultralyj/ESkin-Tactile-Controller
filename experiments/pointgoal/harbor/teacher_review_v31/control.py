"""PointGoal v3.1.2 B. Frozen F with slew-limited release after support loss."""
import torch
from torch.nn.functional import normalize

from harbor.teacher22.edge_control import Control
from harbor.teacher22.authority_model import wheel_commands
from tacdex.cartesian import protect_chassis

NAMES = ("F", "delay", "half_turn", "half_speed", "center", "pause",
         "close_pos", "close_neg", "roll_pos", "roll_neg", "lift_pos", "lift_neg",
         "reach_pos", "reach_neg", "tilt_pos", "tilt_neg")
# v and w are normalized by .35 m/s and .8 rad/s. Wheels are in rad/s.
AUDIT_NAMES = ("f_raw_v", "f_raw_w", "request_v", "request_w", "protected_v", "protected_w",
               "actual_v", "actual_w", "f_actual_v", "f_actual_w", "right_rad_s", "left_rad_s",
               "f_right_rad_s", "f_left_rad_s", "arm_delta", "wheel_error", "action_error",
               "guard_error", "air", "carry", "streak", "loss", "arm_gate", "drive_gate")
LIMITS = (.008, .040, .010, .010, .005)
RATES = (.001, .004, .0005, .0005, .0005)


def center_command(xy, goal, yaw_error, previous):
    """Box-constrained LS in m/s, rad/s. +X left, forward -Y in the base yaw frame."""
    # Wheel origins in robot_tactile.xml are at (+/-0.148, .015574, -.1609).
    # Shift the moment arm to the level axle. The goal displacement is unchanged.
    x, y = xy[:, 0], xy[:, 1]-.015574
    e = goal-xy
    distance = e.norm(dim=1)
    ux, uy = (e * (1.6 / (1.6*distance/.30).clamp_min(1))[:, None]).unbind(1)
    yaw = .5*torch.atan2((2*yaw_error).sin(), (2*yaw_error).cos())
    beta = .015 + .15*(1-distance/.25).clamp(0, 1)
    # H [v,w] = b for ||[-wy, -v+wx] - u||² + yaw and slew penalties.
    hv, hw = 1.10, x.square()+y.square()+beta+.035
    bv = -uy + .10*.35*previous[:, 0]
    bw = -y*ux + x*uy + beta*(2*yaw).clamp(-.8, .8) + .035*.8*previous[:, 1]
    determinant = hv*hw-x.square()
    v0 = ((hw*bv+x*bw)/determinant).clamp(-.35, .35)
    w0 = ((hv*bw+x*bv)/determinant).clamp(-.8, .8)
    # Include both edges of each axis and feasible interior stationary point.
    ve = v0.new_tensor([-.35, .35]).expand(len(v0), 2)
    we = v0.new_tensor([-.8, .8]).expand_as(ve)
    v = torch.cat((v0[:, None], ve, ((bv[:, None]+x[:, None]*we)/hv).clamp(-.35, .35)), 1)
    w = torch.cat((w0[:, None], ((bw[:, None]+x[:, None]*ve)/hw[:, None]).clamp(-.8, .8), we), 1)
    cost = (hv*v.square()+hw[:, None]*w.square()-2*(x[:, None]*v*w+bv[:, None]*v+bw[:, None]*w))
    best = cost.argmin(1, keepdim=True)
    return torch.cat((v.gather(1, best)/.35, w.gather(1, best)/.8), 1)


def arm_command(base, kin, home, limits, sign, state):
    """Map five SI offsets to bounded changes in J1–4. Positive tilt raises the left."""
    tips = kin[:, :6].reshape(-1, 2, 3)
    inward = normalize(tips[:, 1]-tips[:, 0], dim=1)*state[:, :1]
    common = torch.stack((torch.zeros_like(state[:, 2]), -state[:, 3], state[:, 2]), 1)
    anti = torch.cat((inward[:, :2], inward[:, 2:3]+state[:, 4:5]), 1)
    motion = torch.stack((common+anti, common-anti), 1)
    inverse = kin[:, 42:60].reshape(-1, 2, 3, 3)
    dq = (inverse @ motion[..., None]).squeeze(-1)
    roll = state[:, 1:2]*sign
    delta = torch.cat((dq.clamp(-.09, .09), roll[..., None], torch.zeros_like(dq[:, :, :2])), 2)
    delta = delta.flatten(1)
    low, high = limits.unbind(1)
    offset = base * torch.where(base >= 0, high-home, home-low) + delta
    cmd = offset/torch.where(offset >= 0, high-home, home-low)
    saturated = (dq.abs() > .09).any((1, 2)) | ((cmd.abs() >= 1) & (delta != 0)).any(1)
    return torch.where(delta != 0, cmd.clamp(-1, 1), base), saturated


class Control31(Control):
    """Use elapsed = frame - branch_frame. Without elapsed every world replays F.

    The original actor still computes its protected F action. Observe its nominal
    input to LoadedTeacher.protected_mean for one call, then route the candidate
    through the identical protection function there. PointEnv owns the second pass.
    """
    def __init__(self, env, actor, mode="F", policy=None):
        super().__init__(env, actor, mode, policy)
        self.state = self.state.new_zeros((env.num_envs, 5))
        self.audit = self.state.new_zeros((env.num_envs, len(AUDIT_NAMES)))
        self.elapsed = None
        self.variant = env.ids % len(NAMES)
        self.rate = self.state.new_tensor(RATES)
        amplitudes = self.state.new_zeros((len(NAMES), 5))
        axis = torch.diag(self.state.new_tensor(LIMITS))
        amplitudes[6::2], amplitudes[7::2] = axis, -axis
        self.target = amplitudes[self.variant]
        self.streak = torch.zeros_like(env.ids)
        self.loss = torch.zeros_like(env.ids)
        self.released = torch.zeros_like(env.ids, dtype=torch.bool)
        self.air = torch.zeros_like(self.released)
        self.ended = torch.zeros_like(self.released)

    def features(self, obs):
        original = self.actor.protected_mean
        local = "protected_mean" in vars(self.actor)

        def capture(mean, adjust, inputs):
            self.nominal = mean
            return original(mean, adjust, inputs)

        self.actor.protected_mean = capture
        try:
            features = super().features(obs)
            # Legacy probe observers expect the first two offsets and 8 edge channels.
            return torch.cat((features[:, :107], features[:, -8:]), 1)
        finally:
            if local:
                self.actor.protected_mean = original
            else:
                del self.actor.protected_mean

    def act(self, obs, raw):
        env, idx = self.env, self.variant
        t = torch.full_like(idx, -1) if self.elapsed is None else self.elapsed
        loaded = obs["supported"][:, 0].bool()
        adjust = obs["grasp_adjust"]
        carry = adjust[:, 20].bool()
        previous = adjust[:, 18:20]
        xy, goal = obs["geometry"][:, :2], obs["geometry"][:, 33:35]
        # Distinguish airborne transport from a floor goal or a stationary lift.
        # Decide only at the branch boundary. A moving carrier is already released.
        goal_bottom = obs["cloud"][:, 1, :, 2].amin(1)+.25
        moving = carry & (previous.abs().amax(1) > .025)
        transport = (goal_bottom > .055) & (((goal-xy).norm(dim=1) > .12) | moving)
        self.air = torch.where(t == 0, transport, self.air)
        self.streak = torch.where(loaded, torch.where(t == 0, 1, self.streak+1), 0)
        self.loss = torch.where(loaded, 0, torch.where(t == 0, 1, self.loss+1))
        self.released = torch.where(t == 0, moving, self.released) | (self.streak >= 10)
        self.ended = ((self.ended & (t != 0)) | (self.loss >= 5)) & (t >= 0)
        window = self.air & ~self.ended & (t >= 0) & (t < 100)
        self.drive_gate = window & carry & (idx > 0) & (idx < 6)
        tracking = window & (idx >= 6)
        releasing = (self.state != 0).any(1) & (t >= 0) & (t < 100)
        self.arm_gate = tracking | releasing
        self.gate = (self.arm_gate | self.drive_gate)[:, None]

        # Continuous return to zero on transitory unloading and at the end
        # of the 100-frame intervention. No new closing command without support.
        target = torch.where((tracking & loaded)[:, None], self.target, 0.)
        step = target-self.state
        proposed = self.state + step.clamp(-self.rate, self.rate)
        remaining = (99-t).clamp_min(0)[:, None]*self.rate
        prior = self.state
        self.state = torch.where(self.arm_gate[:, None], proposed.clamp(-remaining, remaining), 0.)
        self.rate_error = ((self.state-prior).abs()-self.rate).clamp_min(0).amax(1)
        sign = env.feedback.forearm_rotation[:, :, 2, 0].sign()
        arms, sat = arm_command(self.base[:, :12], obs["kinematics"], env.ready,
                                env.p.limits, sign, self.state)
        self.saturated = sat | (self.arm_gate & (step.abs() > self.rate).any(1))

        f = self.nominal[:, 12:]
        center = center_command(xy, goal, obs["context"][:, 31], previous)
        request = torch.stack((torch.where(idx == 3, f[:, 0]*.5, f[:, 0]),
                               torch.where(idx == 2, f[:, 1]*.5, f[:, 1])), 1)
        request = torch.where((idx == 4)[:, None], center, request)
        stop = ((idx == 1) & ~self.released) | ((idx == 5) & (t < 25))
        request = torch.where(stop[:, None], 0., request)
        self.request = torch.where(self.drive_gate[:, None], request, f)
        candidate = torch.cat((self.nominal[:, :12], self.request), 1)
        first = protect_chassis(candidate, adjust)[:, 12:]
        drive = torch.where(self.drive_gate[:, None], first, self.base[:, 12:])
        action = torch.cat((arms, drive), 1)
        self.reference = protect_chassis(self.base.clamp(-1, 1), adjust)
        self.expected = protect_chassis(action.clamp(-1, 1), adjust)
        self.wheels = wheel_commands(env, action, adjust)
        self.f_wheels = wheel_commands(env, self.base, adjust)
        self.first = drive
        self.carry = carry
        return action

    def after(self, actual, done):
        from tacdex.edge import observe

        env = self.env
        self.edge, self.face, self.loads = observe(env.p, env.episode_length_buf, self.edge, self.face)
        diff = (actual-self.reference).abs()
        wheel = env.p.ctrl[:, :2]
        wheel_error = (wheel-self.wheels).abs().amax(1)
        if env.auto_reset:
            wheel_error = wheel_error.masked_fill(done, 0.)
        arm_delta = diff[:, :12].amax(1)
        protected = diff[:, 12:].amax(1).masked_fill(self.drive_gate, 0.)
        action_error = (actual-self.expected).abs().amax(1)
        error = torch.maximum(torch.maximum(action_error, wheel_error),
                              torch.maximum(protected, arm_delta.masked_fill(self.arm_gate, 0.)))
        error = torch.maximum(error, self.rate_error)
        stats = torch.stack((arm_delta, wheel_error, action_error, error, self.air, self.carry,
                             self.streak, self.loss, self.arm_gate, self.drive_gate), 1)
        self.audit = torch.cat((self.nominal[:, 12:], self.request, self.first, actual[:, 12:],
                                self.reference[:, 12:], wheel, self.f_wheels, stats), 1)
        self.state = self.state.masked_fill(done[:, None], 0.)
        self.ended |= done
        return error, diff.amax(1)
