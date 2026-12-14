"""PointGoal v2.2 teacher-only physical observations and transport shaping."""

import torch


EXTRA_DIM = 70


@torch.no_grad()
def extended(env, obs):
    """Additional physical state, alongside the existing 21 teacher features.

    0:4    full dimensions (m), mass (kg).
    4:14   object height (m), world up in its frame, body-frame v and omega
           (m/s and rad/s). 14:24 gives the same for the mobile base.
    24:42  pairs (normal, world vertical) averaged over the last control step,
           in units of 10 N, in tacdex.armor_metrics.GROUPS order.
    42:44  object vertical slip relative to left/right pads (0.1 m/s units).
    44:46  right and left limited wheel commands (10 rad/s units).
    46:58  desired minus slew-limited arm command (rad).
    58:70  slew-limited minus measured arm angle (rad).

    No score, target pose, case label or planner state is read here.
    """
    p = env.p
    mass = p.fields["body_mass"][:, p.box, None]
    dt_s = env.cfg["dt"] * env.cfg["decimation"]
    active = env.episode_length_buf[:, None] > 0
    # Physics.reset does not clear ArmorLoads until the next advance.
    forces = torch.where(active, p.armor.tensor.flatten(1) / (10 * dt_s), 0.0)
    slip = torch.where(active, obs["teacher"][:, 19:21] * 10, 0.0)

    def body_state(body, velocity):
        rot = p.rot[:, body]
        v_local = (velocity[:, None, :3] @ rot).squeeze(1)
        return p.pos[:, body, 2:3], rot[:, 2], v_local, velocity[:, 3:]

    arm_command = p.ctrl[:, 2:]
    return torch.cat((
        env.size, mass,
        *body_state(p.box, p.v[:, -6:]),
        *body_state(p.base, p.v[:, :6]),
        forces, slip, p.ctrl[:, :2] / 10,
        p.targets - arm_command, arm_command - obs["proprio"][:, :12],
    ), dim=1).clamp(-10, 10)


@torch.no_grad()
def transport_bonus(env, metrics, prev_log_error):
    """Call after PointEnv.step. The caller masks out all auto-reset rows.

    Forearm loads are signed upward forces divided by object weight. The
    negative slip proxy measures downward motion relative to a pad, so a
    coordinated descent to a ground goal can still earn positive progress.
    """
    truth = env.cached["teacher"]
    support = truth[:, 15:17]
    carrying = (
        (support.amin(1) >= 0.10) & (support.sum(1) >= 0.60)
        & (metrics["height_m"] > 0.01)
        & ~env.chassis_touched & ~env.endpoint_touched
        & ~metrics["dropped"] & ~metrics["tipped"]
    )
    gain = (prev_log_error - metrics["log_error"]).clamp(-0.05, 0.05)
    worst_down_m_s = -truth[:, 19:21].amin(1)
    slip_cost = ((worst_down_m_s - 0.01) / 0.09).clamp(0, 1)
    return torch.where(carrying, 0.5 * gain - 0.005 * slip_cost, 0.0)
