"""v3.0. GPU row snapshots for LoadedEnv and edge_control.Control.

Save *between* control cycles, after env.step and Control.after (or after
initial reset/observation), before the next Control.features. Restore at the
same boundary and use the returned observation. Never replay a terminal
transition from the auto-reset state. The captured episode age, scoring and
violation flags survive branching. Truncate the old rollout at each branch.

Only same-model, same-device, same-profile worlds are interchangeable. Use
the environment's Torch/Warp streams. Synchronize explicitly across streams.
RNGs, Schedule.task/episode/noise, policy, optimizer, caller's histories and
rollout accounting stay with the caller. Cached sensor samples transfer, but
future point clouds will differ unless the caller pairs their random draws.
For an empty cache we construct the current observation once, consuming RNG.

Restores solver warm start and integration state, not the global packed
contact list or solver scratch. Read contact summaries / observations only
until the next advance rebuilds contacts. Substeps, sleeping bodies, plugins,
per-slot controller profiles and bitwise deterministic futures are out of scope.
"""

from dataclasses import dataclass

import torch


_ENV = (
    "size goal goal_rot template target_world score_world episode_length_buf "
    "streak reached held lifted dropped tipped max_height max_travel prev_error "
    "prev_approach box_start box_start_rot moved previous contact_seen "
    "chassis_touched endpoint_touched armor_lifted"
).split()
_FEEDBACK = (
    "yaw ticks anchor side anchor_yaw heading integral spin wrist_frame "
    "failed_lift_steps trim_fraction grip_bias reach previous_gap gap_rate "
    "approach_normal reverse_drive on_approach forearm_rotation"
).split()
_DATA = (
    "time qacc_warmstart qacc qfrc_applied xfrc_applied act act_dot history "
    "eq_active mocap_pos mocap_quat userdata sensordata tree_asleep overflow"
).split()
_SKIN = "ticks accum xyz norm force prox good".split()


def _rows(ids, device):
    if ids.dtype != torch.long or ids.ndim != 1 or ids.device != device:
        raise ValueError("Expected one-dimensional torch.long indices on the simulation device")
    return ids.contiguous()


@dataclass(frozen=True)
class Snapshot:
    """Owned row copies, reusable in any order. Treat the contents as immutable."""

    data: dict[str, torch.Tensor]

    def __len__(self):
        return self.data["p.q"].shape[0]

    @torch.inference_mode()
    def select(self, rows):
        rows = _rows(rows, self.data["p.q"].device)
        return Snapshot({k: t.index_select(0, rows) for k, t in self.data.items()})

    @staticmethod
    @torch.inference_mode()
    def cat(parts):
        parts = list(parts)
        if not parts or any(p.data.keys() != parts[0].data.keys() for p in parts):
            raise ValueError("Expected one or more compatible snapshots")
        return Snapshot({k: torch.cat([p.data[k] for p in parts], dim=0)
                         for k in parts[0].data})


def _view(array):
    if isinstance(array, torch.Tensor):
        return array
    import warp as wp
    return wp.to_torch(array)


class Bank:
    """Bind one bank per environment. Warp buffers stay in place for CUDA graphs."""

    def __init__(self, env, control):
        if control.env is not env:
            raise ValueError("Control and bank must share one LoadedEnv")
        self.env, self.control = env, control
        p = env.p
        self.device = p.q.device
        self.fixed = {"model." + k: v for k, v in p.fields.items()}
        for name in ("q", "v", "ctrl", "targets", "rates", "history_t"):
            self.fixed["p." + name] = getattr(p, name)
        self.fixed.update({"armor": p.armor.tensor, "edge": p.edge.tensor,
                           "hit": p.grasp.hit_t, "sides": p.grasp.sides_t,
                           "area": p.grasp.area_t})
        for prefix, source, names in (("d.", p.d, _DATA), ("skin.", p.skin, _SKIN)):
            if source is not None:
                for name in names:
                    array = getattr(source, name)
                    if all(array.shape):
                        self.fixed[prefix + name] = _view(array)

    def _live(self):
        # The environment and controller rebind many of these every step.
        env, c = self.env, self.control
        obs = env.get_observations()
        live = self.fixed.copy()
        live.update(("env." + k, getattr(env, k)) for k in _ENV)
        live.update(("feedback." + k, getattr(env.feedback, k)) for k in _FEEDBACK)
        live.update(("control." + k, getattr(c, k)) for k in ("state", "edge", "face"))
        # armor_profile is a broadcast view of the shared, immutable profile.
        # grasp_adjust, armor_trim and armor_geometry alias the feedback buffers.
        live.update(("obs." + k, t) for k, t in obs.items() if k != "armor_profile")
        return live

    @torch.inference_mode()
    def save(self, ids):
        ids = _rows(ids, self.device)
        return Snapshot({k: t.index_select(0, ids) for k, t in self._live().items()})

    @torch.inference_mode()
    def restore(self, snapshot, dest_ids, source_rows=None):
        """Overwrite unique destinations. Repeated source rows are allowed.

        Provide in-range indices, with no duplicate destinations. No device
        synchronization or host readback is used for validating index values.
        """
        ids = _rows(dest_ids, self.device)
        if source_rows is not None:
            source_rows = _rows(source_rows, self.device)
        if len(ids) != (len(snapshot) if source_rows is None else len(source_rows)):
            raise ValueError("Expected one source row per destination")
        live = self._live()
        data = snapshot.data
        if live.keys() != data.keys():
            raise ValueError(f"Different snapshot fields: {live.keys() ^ data.keys()}")
        for k, dst in live.items():
            src = data[k]
            if (src.shape[1:] != dst.shape[1:] or src.dtype != dst.dtype
                    or src.device != dst.device or dst.shape[0] != self.env.num_envs):
                raise ValueError(f"Incompatible snapshot field: {k}")
        if len(ids):
            for k, dst in live.items():
                src = data[k]
                if source_rows is not None:
                    src = src.index_select(0, source_rows)
                dst.index_copy_(0, ids, src)
            self.env.p.refresh()
        # Keep the fresh boundary observation. Invalidating the whole cache
        # would advance feedback, yaw, integrators and point sampling twice,
        # including for worlds that have not branched.
        return self.env.cached
