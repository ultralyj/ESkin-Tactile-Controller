"""Physical outcome and forearm-taxel checks, v2.3. Sample each physics step."""
import mujoco as mj
import numpy as np


class RolloutCheck:
    skin_threshold = .10  # N per side, for both direct contact and its matched taxels.
    cover_threshold = 1e-4  # N, summed across both forearms and all shell contact points.
    fit_tolerance = .002  # Allow up to 2 mm of compliant contact at a rim or wall.

    def __init__(self, model, data):
        self.m, self.d = model, data
        self.bin_id = model.body("bin").id
        self.ball_id = model.body("payload").id
        self.tray = model.geom("receiver_bottom").id
        self.ball_dof = model.jnt_dofadr[model.body_jntadr[self.ball_id]]
        names = [model.geom(i).name or "" for i in range(model.ngeom)]
        self.shell = {i for i, name in enumerate(names) if name.startswith("bin_")}
        self.balls = set(np.flatnonzero(model.geom_bodyid == self.ball_id))
        self.supports = {i for i, name in enumerate(names)
                         if name == "floor" or name.startswith(("stand", "receiver_"))}
        self.floor = {i for i, name in enumerate(names) if name == "floor"}
        self.tray_sides = [i for i, name in enumerate(names)
                           if name.startswith("receiver_") and i != self.tray]
        if not self.shell or not self.balls:
            raise ValueError("Expected bin_* collision geoms and a payload geom")
        spheres = [i for i in self.balls if model.geom_type[i] == mj.mjtGeom.mjGEOM_SPHERE]
        if len(spheres) != 1:
            raise ValueError("Expected one spherical payload geom")
        self.ball_geom = spheres[0]
        self.radius = float(model.geom_size[self.ball_geom, 0])
        self._measure_bin()
        self.labels = [name or f"{model.body(model.geom_bodyid[i]).name}/geom{i}"
                       for i, name in enumerate(names)]
        parents = model.body_parentid
        def below(root_names):
            bodies = {model.body(name).id for name in root_names}
            for body in range(1, model.nbody):
                if parents[body] in bodies:
                    bodies.add(body)
            return set(np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))))
        self.robot = below(["base_link"])
        self.hands = below(["l_link5", "r_link5"])
        forearms = below(["l_link4", "r_link4"]) - self.hands
        # Each lower-arm CAD cover body owns both a visual mesh and several collision hulls.
        cover_bodies = {model.geom_bodyid[i] for i in forearms if names[i].startswith("cover_")}
        self.covers = {i for i in forearms if model.geom_bodyid[i] in cover_bodies}
        self.pads = {}
        for i in forearms:
            for side, prefix in enumerate(("pad_left_lower_", "pad_right_lower_")):
                if names[i].startswith(prefix):
                    sensor = model.sensor(names[i][4:])
                    if sensor.type[0] != mj.mjtSensor.mjSENS_TOUCH:
                        raise ValueError(f"Missing matching touch taxel for {names[i]}")
                    self.pads[i] = (side, int(sensor.adr[0]))
        if {side for side, _ in self.pads.values()} != {0, 1}:
            raise ValueError("Expected matched lower-arm collision pads and touch taxels on both sides")
        self.task_geoms = self.shell | self.balls | (self.supports - self.floor)
        self.cover_peaks, self.other_peaks, self.hand_peaks = {}, {}, {}
        self.cover_peak_total = 0.
        self.first_cover_load = self.first_payload_obstacle = None
        self.payload_obstacle_peaks = {}
        self.receiver_geoms = {self.tray, *self.tray_sides}
        self.first_hand_contact = self.first_other_load = None
        self.skin_peak = np.zeros(2)
        self.pad_peak = np.zeros(2)
        self.active_boards = set()
        self.contact_by_phase = {}
        self.airborne_loads_by_phase = {}
        self.tray_min, self.tray_max = self._tray_bounds()
        self.tray_top = max((self._bounds(i)[1][2] for i in self.tray_sides),
                            default=.13)
        self.mouth_center = np.r_[(self.mouth_min + self.mouth_max) / 2., self.height]
        self.bin_center = (self.out_min + self.out_max) / 2.
        self.effective_tray_min = self.tray_min + self.radius
        self.effective_tray_max = self.tray_max - self.radius
        self.initial_bottom = self._bottom()
        self.prev = self._ball_local()
        self.started_inside = bool(self.floor_z + self.radius - self.fit_tolerance <= self.prev[2] <= self.height - self.radius
                                   and self._inside_opening(self.prev))
        self.prev_time = float(data.time)
        self.events = dict(grasp=None, lift=None, tip=None, mouth_crossing=None,
                           emptied=None, caught=None, upright=None)
        self.grasp_duration = self.settled_duration = self.upright_duration = 0.
        self.grip_gap = self.max_grip_gap = 0.
        self.landed_outside = self.touched_support = self.side_exit = False
        self.pending_exit = None
        self.max_lift = self.max_pitch = 0.
        self.tip_geometry = None
        self.last = {}

    def _bounds(self, geom):
        center = self.d.geom_xpos[geom]
        half = np.abs(self.d.geom_xmat[geom].reshape(3, 3)) @ self.m.geom_size[geom]
        return center - half, center + half

    def _measure_bin(self):
        # Box primitives measured in bin coordinates, independent of its initial world pose.
        m, d = self.m, self.d
        rotation = self._rotation()
        corners = {}
        for name in ("bin_bottom", "bin_left", "bin_right", "bin_front", "bin_back"):
            i = m.geom(name).id
            if m.geom_type[i] != mj.mjtGeom.mjGEOM_BOX:
                raise ValueError(f"{name} must be a box primitive")
            center = rotation.T @ (d.geom_xpos[i] - d.xpos[self.bin_id])
            extents = np.abs(rotation.T @ d.geom_xmat[i].reshape(3, 3)) @ m.geom_size[i]
            corners[name] = (center - extents, center + extents)
        self.out_min = np.min([c[0] for c in corners.values()], axis=0)
        self.out_max = np.max([c[1] for c in corners.values()], axis=0)
        self.floor_z = float(corners["bin_bottom"][1][2])
        self.height = float(self.out_max[2])
        self.mouth_min, self.mouth_max = self.out_min[:2].copy(), self.out_max[:2].copy()
        for name, (lo, hi) in corners.items():
            if name != "bin_bottom":
                axis = int(np.argmin((hi - lo)[:2]))
                if (hi + lo)[axis] < (self.out_min + self.out_max)[axis]:
                    self.mouth_min[axis] = hi[axis]
                else:
                    self.mouth_max[axis] = lo[axis]

    def _tray_bounds(self):
        low, high = self._bounds(self.tray)
        low, high = low[:2].copy(), high[:2].copy()
        for i in self.tray_sides:
            lo, hi = self._bounds(i)
            axis = int(np.argmin((hi - lo)[:2]))
            if self.d.geom_xpos[i, axis] < self.d.geom_xpos[self.tray, axis]:
                low[axis] = max(low[axis], hi[axis])
            else:
                high[axis] = min(high[axis], lo[axis])
        return low, high

    def _rotation(self):
        return self.d.xmat[self.bin_id].reshape(3, 3)

    def _bottom(self):
        z_axis = self._rotation()[2]
        return float(self.d.xpos[self.bin_id, 2]
                     + np.minimum(z_axis * self.out_min, z_axis * self.out_max).sum())

    def _ball_local(self):
        return self._rotation().T @ (self.d.geom_xpos[self.ball_geom] - self.d.xpos[self.bin_id])

    def _inside_opening(self, local):
        margin = self.radius - self.fit_tolerance
        return bool(np.all(local[:2] >= self.mouth_min + margin)
                    and np.all(local[:2] <= self.mouth_max - margin))

    def _contacts(self, phase):
        shell_contacts, ball_contacts = set(), set()
        pad_force, skin = np.zeros(2), np.zeros(2)
        matched_sensors = set()
        cover_load, other_load, hand_load, ball_touches = {}, {}, {}, {}
        force = np.zeros(6)
        for i, (a, b) in enumerate(self.d.contact.geom):
            if a not in self.task_geoms and b not in self.task_geoms:
                continue
            mj.mj_contactForce(self.m, self.d, i, force)
            normal = float(max(0., force[0]))
            if (a in self.shell and b in self.covers) or (b in self.shell and a in self.covers):
                name = self.labels[b if a in self.shell else a]
                cover_load[name] = cover_load.get(name, 0.) + normal
            if a in self.balls or b in self.balls:
                other = b if a in self.balls else a
                if normal > 1e-4 or self.d.contact[i].dist <= 0.:
                    ball_touches[other] = ball_touches.get(other, 0.) + normal
            if (a in self.hands and b in self.task_geoms) or (b in self.hands and a in self.task_geoms):
                hand, task = (a, b) if a in self.hands else (b, a)
                if normal > 1e-4 or self.d.contact[i].dist <= 0.:
                    label = self.labels[hand] + " / " + self.labels[task]
                    hand_load[label] = hand_load.get(label, 0.) + normal
                    if self.first_hand_contact is None:
                        self.first_hand_contact = dict(phase=phase, time_s=float(self.d.time), pair=label)
            if normal <= 1e-4:
                continue
            if a in self.shell or b in self.shell:
                other = b if a in self.shell else a
                shell_contacts.add(other)
                if other in self.pads:
                    side, sensor = self.pads[other]
                    pad_force[side] += normal
                    if normal > 1e-4 and self.d.sensordata[sensor] > 1e-4:
                        self.active_boards.add(self.labels[other][4:].rsplit("_c", 1)[0])
                    if sensor not in matched_sensors:
                        matched_sensors.add(sensor)
                        skin[side] += max(0., self.d.sensordata[sensor])
                elif other in self.robot and other not in self.covers:
                    name = self.labels[other]
                    other_load[name] = other_load.get(name, 0.) + normal
            if a in self.balls or b in self.balls:
                ball_contacts.add(b if a in self.balls else a)
        for peaks, loads in ((self.cover_peaks, cover_load), (self.other_peaks, other_load),
                             (self.hand_peaks, hand_load)):
            for name, value in loads.items():
                peaks[name] = max(peaks.get(name, 0.), value)
        if self.first_other_load is None and sum(other_load.values()) > 1e-4:
            self.first_other_load = dict(phase=phase, time_s=float(self.d.time), loads_N=other_load.copy())
        cover_total = sum(cover_load.values())
        self.cover_peak_total = max(self.cover_peak_total, cover_total)
        if self.first_cover_load is None and cover_total > self.cover_threshold:
            self.first_cover_load = dict(phase=phase, time_s=float(self.d.time), loads_N=cover_load.copy())
        self.skin_peak = np.maximum(self.skin_peak, skin)
        self.pad_peak = np.maximum(self.pad_peak, pad_force)
        return shell_contacts, ball_contacts, pad_force, skin, cover_load, other_load, hand_load, ball_touches

    def sample(self, phase):
        t = float(self.d.time)
        dt = max(0., t - self.prev_time)
        shell_contacts, ball_contacts, pad, skin, covers, others, hands, ball_touches = self._contacts(phase)
        left, right = (bool(x) for x in ((pad > self.skin_threshold) & (skin > self.skin_threshold)))
        bilateral = left and right
        stats = self.contact_by_phase.setdefault(phase, dict(samples=0, bilateral_samples=0,
            peak_left_skin_N=0., peak_right_skin_N=0., hand_contact_samples=0))
        stats["samples"] += 1
        stats["bilateral_samples"] += int(bilateral)
        stats["hand_contact_samples"] += int(bool(hands))
        stats["peak_left_skin_N"] = max(stats["peak_left_skin_N"], float(skin[0]))
        stats["peak_right_skin_N"] = max(stats["peak_right_skin_N"], float(skin[1]))
        supported = bool(shell_contacts & self.supports)
        if not supported and phase in ("lift", "tip", "hold", "return"):
            loads = self.airborne_loads_by_phase.setdefault(phase, dict(samples=0))
            loads["samples"] += 1
            for key, value in zip(("left_pad_N", "right_pad_N", "left_skin_N", "right_skin_N"),
                                  (*pad, *skin)):
                value = float(value)
                group = loads.setdefault(key, dict(min=value, mean=value, max=value))
                group["min"] = min(group["min"], value)
                group["max"] = max(group["max"], value)
                group["mean"] += (value - group["mean"]) / loads["samples"]
        lift = self._bottom() - self.initial_bottom
        rotation = self._rotation()
        up = rotation[:, 2]
        center_xy = (self.d.xpos[self.bin_id] + rotation @ self.bin_center)[:2]
        mouth_xy = (self.d.xpos[self.bin_id] + rotation @ self.mouth_center)[:2]
        mouth_over_tray = bool(np.all(mouth_xy >= self.effective_tray_min)
                               and np.all(mouth_xy <= self.effective_tray_max))
        target = np.clip(center_xy, self.effective_tray_min, self.effective_tray_max)
        if np.linalg.norm(target - center_xy) < 1e-6:
            target = (self.effective_tray_min + self.effective_tray_max) / 2.
        delta = target - center_xy
        forward = float(up[:2] @ delta / max(np.linalg.norm(delta), 1e-9))
        directed_at_tray = mouth_over_tray or forward >= max(.25, .85 * np.linalg.norm(up[:2]))
        tilt = float(np.degrees(np.arccos(np.clip(up[2], -1., 1.))))
        pitch = tilt if mouth_over_tray else float(np.degrees(np.arctan2(forward, up[2])))
        self.max_lift = max(self.max_lift, lift)
        self.max_pitch = max(self.max_pitch, pitch)
        event = self.events
        if phase in ("grasp", "lift") and bilateral:
            self.grasp_duration += dt
            if self.grasp_duration >= .05 and event["grasp"] is None:
                event["grasp"] = t
        else:
            self.grasp_duration = 0.
        if (phase in ("lift", "tip") and event["grasp"] is not None and event["lift"] is None
                and lift >= .10 and bilateral and not supported):
            event["lift"] = t
        if event["lift"] is not None:
            self.touched_support |= supported
            self.grip_gap = 0. if bilateral else self.grip_gap + dt
            self.max_grip_gap = max(self.max_grip_gap, self.grip_gap)
            if (phase in ("tip", "hold") and tilt >= 95. and directed_at_tray
                    and t > event["lift"] and not self.touched_support and bilateral and event["tip"] is None):
                event["tip"] = t
                self.tip_geometry = dict(bin_center_xy_m=center_xy.tolist(), mouth_center_xy_m=mouth_xy.tolist(),
                                         tray_target_xy_m=target.tolist(), mouth_over_tray=mouth_over_tray)

        local = self._ball_local()
        pouring = phase in ("tip", "hold") and event["lift"] is not None
        if event["emptied"] is None:
            # Interpolate the ball centre at the moving mouth plane in bin coordinates.
            if self.prev[2] < self.height <= local[2]:
                alpha = (self.height - self.prev[2]) / (local[2] - self.prev[2])
                crossing = self.prev + alpha * (local - self.prev)
                if pouring and self.started_inside and self._inside_opening(crossing):
                    self.pending_exit = self.prev_time + float(alpha) * dt
                else:
                    self.side_exit = True
            if local[2] < self.height:
                self.pending_exit = None
            if local[2] < self.height - self.radius and (
                    np.any(local < self.out_min - self.radius)
                    or np.any(local[:2] > self.out_max[:2] + self.radius)):
                self.side_exit = True
            if pouring and self.pending_exit is not None and local[2] >= self.height + self.radius:
                event["mouth_crossing"], event["emptied"] = self.pending_exit, t
        if self.pending_exit is not None or event["emptied"] is not None:
            for geom, normal in ball_touches.items():
                if geom in self.receiver_geoms or (geom in self.shell and event["emptied"] is None):
                    continue
                name = self.labels[geom]
                self.payload_obstacle_peaks[name] = max(self.payload_obstacle_peaks.get(name, 0.), normal)
                if self.first_payload_obstacle is None:
                    self.first_payload_obstacle = dict(phase=phase, time_s=t, geom=name, normal_N=normal)
        self.prev, self.prev_time = local, t
        self.landed_outside |= bool(ball_contacts & self.floor)
        center = self.d.geom_xpos[self.ball_geom]
        margin = self.radius - self.fit_tolerance
        speed = float(np.linalg.norm(self.d.qvel[self.ball_dof:self.ball_dof + 3]))
        in_tray = bool(np.all(center[:2] >= self.tray_min + margin)
                       and np.all(center[:2] <= self.tray_max - margin)
                       and center[2] + self.radius <= self.tray_top + self.fit_tolerance)
        resting = in_tray and self.tray in ball_contacts and speed < .05
        self.settled_duration = self.settled_duration + dt if resting and event["emptied"] is not None else 0.
        if self.settled_duration >= .25 and event["caught"] is None:
            event["caught"] = t
        upright = phase == "return" and tilt <= 8. and bilateral and not supported
        self.upright_duration = self.upright_duration + dt if upright and event["tip"] is not None else 0.
        if self.upright_duration >= .10 and event["upright"] is None:
            event["upright"] = t
        self.last = dict(time_s=t, phase=phase, left_contact=left, right_contact=right,
                         left_pad_N=float(pad[0]), right_pad_N=float(pad[1]),
                         left_skin_N=float(skin[0]), right_skin_N=float(skin[1]),
                         mouth_over_tray=mouth_over_tray, directed_at_tray=bool(directed_at_tray),
                         forearm_cover_N=sum(covers.values()), other_robot_N=sum(others.values()),
                         hand_contact=bool(hands), hand_contact_N=sum(hands.values()),
                         support_contact=supported, clearance_gain_m=lift, forward_tilt_deg=pitch,
                         tilt_deg=tilt, payload_local_z_m=float(local[2]), payload_in_tray=in_tray,
                         payload_speed_m_s=speed)
        return self.last

    def result(self):
        e = self.events
        checks = dict(started_inside=self.started_inside, bilateral_grasp=e["grasp"] is not None,
                      hands_clear_throughout=self.first_hand_contact is None,
                      no_other_robot_load=self.first_other_load is None,
                      no_forearm_cover_load=self.first_cover_load is None,
                      lifted=e["lift"] is not None, forward_tip=e["tip"] is not None,
                      stayed_airborne=e["lift"] is not None and not self.touched_support,
                      retained_grip=e["lift"] is not None and self.max_grip_gap <= .10,
                      exited_through_mouth=e["emptied"] is not None and not self.side_exit,
                      payload_off_floor=not self.landed_outside,
                      payload_only_receiver_after_exit=e["emptied"] is not None and self.first_payload_obstacle is None,
                      settled_in_receiver=self.settled_duration >= .25,
                      returned_upright=self.upright_duration >= .10,
                      numerical_stability=not bool(self.d.warning.number.any())
                      and bool(np.isfinite(self.d.qpos).all() and np.isfinite(self.d.qvel).all()))
        return dict(success=all(checks.values()), checks=checks, events_s=dict(e),
                    tip_geometry=self.tip_geometry,
                    peak_skin_N=dict(zip(("left", "right"), self.skin_peak.tolist())),
                    peak_pad_N=dict(zip(("left", "right"), self.pad_peak.tolist())),
                    active_forearm_boards=sorted(self.active_boards),
                    peak_forearm_cover_by_geom_N=dict(self.cover_peaks),
                    peak_forearm_cover_total_N=self.cover_peak_total, first_cover_load=self.first_cover_load,
                    first_payload_obstacle=self.first_payload_obstacle,
                    post_exit_obstacle_peak_N=dict(self.payload_obstacle_peaks),
                    peak_other_robot_by_geom_N=dict(self.other_peaks),
                    peak_hand_by_pair_N=dict(self.hand_peaks),
                    first_hand_contact=self.first_hand_contact, first_other_load=self.first_other_load,
                    contact_by_phase=self.contact_by_phase, airborne_loads_by_phase=self.airborne_loads_by_phase,
                    max_clearance_gain_m=self.max_lift, max_forward_tilt_deg=self.max_pitch,
                    longest_bilateral_contact_loss_s=self.max_grip_gap,
                    receiver_settled_s=self.settled_duration, final_upright_s=self.upright_duration,
                    final=dict(self.last))
