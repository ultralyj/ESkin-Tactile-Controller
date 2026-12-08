"""v1.2 box-frame docking for the lift and place teacher."""
import numpy as np

from place import DT, ramp


def aligned_approach(env, front_distance, stop_tolerance, hook):
    """Drive along a smooth lateral transition onto the box's approach axis."""
    target = env.d.xpos[env.box, :2].copy()
    box_yaw = np.arctan2(env.d.xmat[env.box, 3], env.d.xmat[env.box, 0])
    right = np.array([np.cos(box_yaw), np.sin(box_yaw)])
    back = np.array([-right[1], right[0]])
    start = env.d.xpos[env.base, :2] - target
    # At rest, the nominal v1.1 approach leaves the base 13.58 mm beyond
    # the commanded face standoff. Use that measured world-space endpoint.
    stop_depth = env.m.geom_size[env.boxgeom, 1] + front_distance + .01358
    initial_side = start @ right
    # Straighten for the last half metre to meet the two box faces symmetrically.
    transition = max(.20, start @ back - stop_depth - .50)
    for tick in range(round(25 / DT)):
        rel = env.d.xpos[env.base, :2] - target
        remaining = rel @ back - stop_depth
        u = np.clip((remaining - .50) / transition, 0., 1.)
        desired_side = initial_side * ramp(u)
        forward_slope = -initial_side * 6 * u * (1 - u) / transition
        cross_error = rel @ right - desired_side
        desired_yaw = box_yaw + np.arctan(forward_slope - 8 * cross_error)
        if remaining < .025:
            desired_yaw = box_yaw
        actual_yaw = np.arctan2(env.d.xmat[env.base, 3], env.d.xmat[env.base, 0])
        yaw_error = desired_yaw - actual_yaw
        yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
        if abs(remaining) < .00006 and abs(yaw_error) < .00025:
            break
        speed = np.clip(2.5 * remaining, -.03, .18) * max(0., np.cos(yaw_error))
        turn = np.clip(4.0 * yaw_error, -.75, .75)
        env.step(env.open * ramp(tick * DT / 3), speed, turn, hook)
    else:
        raise RuntimeError("Box-frame approach timed out")
    for _ in range(12):
        env.step(env.open, hook=hook)
