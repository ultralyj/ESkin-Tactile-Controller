"""Round 6 v1.0. Terminal damping from point-cloud centres and heading odometry."""

import torch


CONFIG = {
    "version": "1.0",
    "velocity_gain": 0.5,
    "sample_period_s": 0.02,
    "forward_m_s_per_action": 0.35,
    "full_damping_radius_m": 0.02,
    "zero_damping_radius_m": 0.06,
    "terminal_command_limit": 0.35,
    "transport_cap_multiplier": 0.80,
}


def estimate_drive_correction(observer, shape):
    """Return a normalized drive correction using two consecutive observations."""
    current, target = shape.chunk(2, dim=1)
    local = current[:, :2] - target[:, :2]
    cos, sin = observer.yaw.cos(), observer.yaw.sin()
    offset = torch.stack((cos * local[:, 0] - sin * local[:, 1],
                          sin * local[:, 0] + cos * local[:, 1]), dim=1)
    # The goal is fixed within an episode: subtracting both centres removes base
    # translation; rotating by observed heading removes changes of base heading.
    if not hasattr(observer, "_damping_previous"):
        observer._damping_previous = torch.full_like(offset, torch.nan)
        observer._damping_axis = torch.zeros_like(offset)
    first = observer._damping_previous[:, 0].isnan()
    initial_axis = torch.nn.functional.normalize(-offset, dim=1, eps=1e-6)
    axis = torch.where(first[:, None], initial_axis, observer._damping_axis)
    delta = torch.where(first[:, None], 0.0, offset - observer._damping_previous)
    along_m_s = (delta * axis).sum(1) / CONFIG["sample_period_s"]
    observer._damping_previous = offset.detach()
    observer._damping_axis = axis.detach()
    # Positive drive is local -Y, expressed here in the same frame as axis.
    forward_projection = axis[:, 0] * sin - axis[:, 1] * cos
    return -CONFIG["velocity_gain"] * along_m_s * forward_projection / CONFIG["forward_m_s_per_action"]


def terminal_drive(action, trim, correction):
    """Preserve terminal blending, transport cap and the original trim saturation."""
    blend = trim[:, 9]
    shift = trim[:, 25:28]
    norm_xy = shift[:, :2].norm(dim=1)
    outer, inner = CONFIG["zero_damping_radius_m"], CONFIG["full_damping_radius_m"]
    t = ((outer - norm_xy) / (outer - inner)).clamp(0, 1)
    weight = t.square() * (3 - 2 * t)
    limit = CONFIG["terminal_command_limit"]
    position_term = (-trim[:, 6] * shift[:, 1]).clamp(-limit, limit)
    terminal = (position_term + weight * correction).clamp(-limit, limit)
    return torch.lerp(action[:, 12], terminal, blend).clamp(-1, 1)


def install():
    """Install the same candidate in each fresh training or evaluation process."""
    from tacdex import cartesian

    cls = cartesian.CartesianObservation
    if getattr(cls, "_round6_installed", False):
        return
    observe = cls.observe
    reset = cls.reset
    new_target = cls.new_target
    align = cartesian.align_with_armor

    def observe_damped(self, cloud, proprio):
        shape, context, kinematics = observe(self, cloud, proprio)
        if self.armor_trim is not None:
            correction = estimate_drive_correction(self, shape)
            self.armor_trim = torch.cat((self.armor_trim, correction[:, None]), dim=1)
        return shape, context, kinematics

    def reset_damped(self, ids):
        reset(self, ids)
        if hasattr(self, "_damping_previous"):
            self._damping_previous[ids] = torch.nan

    def new_target_damped(self, ids):
        new_target(self, ids)
        if hasattr(self, "_damping_previous"):
            self._damping_previous[ids] = torch.nan

    def align_damped(action, kinematics, trim, home, upper, lower):
        if trim.shape[1] != 32:
            raise ValueError("Round 6 policy requires the 32-column damped observation")
        original = align(action, kinematics, trim[:, :31], home, upper, lower)
        drive = terminal_drive(action, trim, trim[:, 31])
        return torch.cat((original[:, :12], drive[:, None], original[:, 13:]), dim=1)

    cls.observe = observe_damped
    cls.reset = reset_damped
    cls.new_target = new_target_damped
    cartesian.align_with_armor = align_damped
    cls._round6_installed = True
