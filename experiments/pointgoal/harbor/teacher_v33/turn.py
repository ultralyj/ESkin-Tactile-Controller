"""3.3.2-R2. Observe the first physical turn opportunity, not the future loss time.

The hold controller is unchanged. Before its phase transition it emits exactly
F. This wrapper postpones a binary allow/veto decision to that same transition,
and cannot reactivate after five unsupported frames or after a veto.
"""
import torch


NAMES = (
    "distance_m", "abs_steer_rad", "reverse", "abs_heading_rad", "signed_steer_rad",
    "abs_arrival_turn_rad", "box_to_goal_xy_m", "turn_side_dx_m", "shift_y_m", "shift_z_m",
    "post_turn_side_m", "post_turn_depth_m", "roll_error", "side_pitch", "side_yaw",
    "width_m", "depth_m", "height_m", "forward_command", "turn_command", "turn_rate_rad_s",
    "seconds_left", "relative_height_m", "relative_height_change_m", "min_support_weight",
    "min_normal_weight", "normal_asymmetry", "min_relative_speed_m_s", "servo_error_rad",
    "arm_request_rad", "lateral_box_offset_m", "abs_roll_error",
)


def observation(c, obs):
    """All features use the same observation available before computing this command."""
    ctx, g, trim, truth = (obs[k] for k in ("context", "geometry", "armor_trim", "teacher"))
    d, steer, reverse, yaw = ctx[:, 28:32].unbind(1)
    sign = yaw.sign()
    beta = yaw-steer
    shift = g[:, 33:36]-g[:, :3]
    x, y = g[:, 33], g[:, 34]
    post_x = yaw.cos()*x + yaw.sin()*y-g[:, 0]
    post_y = -yaw.sin()*x + yaw.cos()*y-g[:, 1]
    roll, pitch, angle = trim[:, 22:25].unbind(1)
    v, w = obs["grasp_adjust"][:, 18:20].unbind(1)
    omega = (obs["proprio"][:, 27:30]*obs["proprio"][:, 30:33]).sum(1)
    time_left = (1000-c.env.episode_length_buf)*.02
    z = c.history[:, -1, 6]
    normal = truth[:, 17:19]
    ctrl = c.env.p.ctrl[:, 2:]
    q = obs["kinematics"][:, -12:]
    lo, hi = c.env.p.limits.unbind(1)
    home = c.env.ready
    nominal = c.base[:, :12]
    ref = home+nominal*torch.where(nominal>=0, hi-home, home-lo)
    return torch.stack((
        d, steer.abs(), reverse, yaw.abs(), sign*steer,
        torch.atan2(beta.sin(), beta.cos()).abs(), shift[:, :2].norm(dim=1),
        shift[:, 0]*sign, shift[:, 1], shift[:, 2], post_x*sign, post_y,
        roll, pitch*sign, angle*sign, g[:, 3], g[:, 4], g[:, 5],
        v, w*sign, omega*sign, time_left, z, z-c.history[:, -6, 6],
        truth[:, 15:17].amin(1), normal.amin(1), (normal[:, 0]-normal[:, 1])*sign,
        truth[:, 19:21].amin(1), (ctrl-q).abs().amax(1), (ref-ctrl).abs().amax(1),
        g[:, 0]*sign, roll.abs(),
    ), 1)


class Window:
    """Call once between features and act. Only the first eligible turn can proceed."""
    def __init__(self, ids):
        self.armed = torch.zeros_like(ids, dtype=torch.bool)
        self.closed = self.armed.clone()
        self.at = torch.full_like(ids, -1)
        self.x = torch.zeros(len(ids), len(NAMES), device=ids.device)
        self.choices = torch.zeros_like(ids)

    def watch(self, c, obs):
        self.armed |= c.ready_mask
        self.closed |= self.armed & ~c.loaded & (c.loss >= 4)
        ctx = obs["context"]
        ready = (self.armed & ~self.closed & c.air & c.loaded & c.carry
                 & (ctx[:, 28] < .215) & (ctx[:, 31].abs() > .29))
        self.closed |= ready
        self.at = torch.where(ready, c.env.episode_length_buf, self.at)
        self.x = torch.where(ready[:, None], observation(c, obs), self.x)
        return ready

    def act(self, c, obs, selector):
        ready = self.watch(c, obs)
        c.ready_mask = ready
        decision = selector(self.x)
        self.choices = torch.where(ready, decision, self.choices)
        return self.choices
