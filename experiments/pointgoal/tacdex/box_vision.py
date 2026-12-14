"""Online single-carton RGB-D observations in a gravity-aligned world frame."""

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError


class HeadRGBD:
    """Read calibrated metric depth and colour, without segmentation IDs."""

    def __init__(self, model, width=320, height=240, camera="head_rgbd"):
        import mujoco

        self.camera = model.camera(camera).id
        self.fovy = float(model.cam_fovy[self.camera])
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.options = mujoco.MjvOption()
        self.options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.options.sitegroup[:] = 0

    def read(self, data):
        self.renderer.update_scene(data, camera=self.camera, scene_option=self.options)
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()
        return (rgb, depth, data.cam_xpos[self.camera].copy(),
                data.cam_xmat[self.camera].reshape(3, 3).copy(), self.fovy)

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@dataclass(frozen=True)
class BoxEstimate:
    center: np.ndarray
    rotation: np.ndarray  # columns are box axes in world coordinates
    size: np.ndarray
    cloud: np.ndarray
    age_s: float
    fresh: bool


def _visible_surface(rgb, depth, position, rotation, fovy):
    """Use the carton's colour and depth discontinuities; return points and normals."""
    h, w = depth.shape
    focal = h / (2 * np.tan(np.deg2rad(fovy) / 2))
    red, green, blue = np.moveaxis(rgb.astype(np.float32), -1, 0)
    carton = ((red - green > 12) & (green - blue > 8)
              & (red > 1.18 * green) & (green > 1.18 * blue))
    mask = carton & np.isfinite(depth) & (depth > .04) & (depth < 5.)
    components, count = ndimage.label(mask)
    if not count:
        return None
    # Isolated mixed-colour pixels at lit metal edges do not define a box face.
    areas = np.bincount(components.ravel())[1:]
    mask = components == (int(areas.argmax()) + 1)
    rows, cols = np.where(mask)
    if len(rows) < 45:
        return None

    def backproject(v, u):
        z = depth[v, u]
        camera = np.column_stack(((u + .5 - w / 2) * z / focal,
                                  (h / 2 - v - .5) * z / focal, -z))
        return camera @ rotation.T + position

    points = backproject(rows, cols)
    # Differencing adjacent samples on a depth edge would invent a face normal.
    interior = ndimage.binary_erosion(mask)
    v, u = np.where(interior)
    if len(v) < 24:
        return None
    dx = backproject(v, u + 1) - backproject(v, u - 1)
    dy = backproject(v + 1, u) - backproject(v - 1, u)
    normal = np.cross(dx, dy)
    length = np.linalg.norm(normal, axis=1)
    good = ((length > 1.e-10) & (np.linalg.norm(dx, axis=1) < .09)
            & (np.linalg.norm(dy, axis=1) < .09))
    face_points = backproject(v[good], u[good])
    normal = normal[good] / length[good, None]
    # Orient each normal towards the camera.
    normal *= np.where(np.sum(normal * (position - face_points), axis=1) > 0, 1, -1)[:, None]
    clipped = (rows.min() == 0 or cols.min() == 0 or rows.max() == h-1 or cols.max() == w-1)
    return points, face_points, normal, clipped


def _rectangle(xy):
    """Minimum-area rectangle of the horizontal top face."""
    try:
        hull = xy[ConvexHull(xy).vertices]
    except QhullError:
        return None
    edges = np.roll(hull, -1, axis=0) - hull
    axes = edges / np.linalg.norm(edges, axis=1, keepdims=True)
    orthogonal = np.column_stack((-axes[:, 1], axes[:, 0]))
    a, b = hull @ axes.T, hull @ orthogonal.T
    area = np.ptp(a, axis=0) * np.ptp(b, axis=0)
    k = int(np.argmin(area))
    rotation = np.column_stack((axes[k], orthogonal[k]))
    local = xy @ rotation
    lo, hi = local.min(0), local.max(0)
    coverage = abs(np.sum(hull[:, 0] * np.roll(hull[:, 1], -1)
                          - hull[:, 1] * np.roll(hull[:, 0], -1))) / (2 * area[k])
    return rotation, (lo + hi) / 2 @ rotation.T, hi - lo, coverage


def _initial_pose(points, face_points, normals, clipped, floor_z):
    # The first sighting is a grounded upright carton. A vertical face alone
    # cannot reveal depth. Require its top footprint plus a side reaching ground.
    top = normals[:, 2] > .985
    side = abs(normals[:, 2]) < .1
    if clipped or top.sum() < 24 or side.sum() < 16:
        return None
    top_z = np.median(face_points[top, 2])
    if abs(np.quantile(points[:, 2], .01) - floor_z) > .05:
        return None
    top_points = points[np.abs(points[:, 2] - top_z) < .003]
    if len(top_points) < 24:
        return None
    footprint = _rectangle(top_points[:, :2])
    if footprint is None:
        return None
    frame, center_xy, sides, coverage = footprint
    size = np.r_[sides, top_z - floor_z]
    if coverage < .88 or size.min() < .06:
        return None
    rotation = np.eye(3)
    rotation[:2, :2] = frame
    return np.r_[center_xy, (top_z + floor_z) / 2], rotation, size


def _update_pose(points, face_points, normals, prior):
    # Associate visible planes with locked cuboid axes. Two planes constrain
    # orientation; the unobservable tangential translation stays at its prior
    # until a visible silhouette rules that position out.
    projected = normals @ prior.rotation
    labels = abs(projected).argmax(axis=1)
    axes, measured, groups = [], [], {}
    for axis in range(3):
        component = projected[:, axis]
        selected = (labels == axis) & (abs(component) > .92)
        if selected.sum() < 10:
            continue
        sign = 1 if np.median(component[selected]) >= 0 else -1
        selected &= sign * component > .92
        normal = np.median(normals[selected], axis=0) * sign
        measured.append(normal / np.linalg.norm(normal))
        axes.append(np.eye(3)[axis])
        groups[axis] = (face_points[selected], sign)
    if len(axes) < 2:
        return None
    u, _, vt = np.linalg.svd(np.asarray(measured).T @ axes)
    u[:, -1] *= np.linalg.det(u @ vt)
    rotation = u @ vt
    local = points @ rotation
    lo, hi = np.quantile(local, [.002, .998], axis=0)
    # Incompatible extents indicate background contamination or bad association.
    if np.any(hi - lo > prior.size + .04):
        return None
    half = prior.size / 2
    center = np.clip(prior.center @ rotation, hi - half, lo + half)
    for axis, (observed, sign) in groups.items():
        center[axis] = np.median(observed @ rotation[:, axis]) - sign * half[axis]
    return center @ rotation.T, rotation, prior.size


def _surface(size, seed):
    """128 reproducible, face-area weighted surface points with all faces present."""
    rng = np.random.default_rng(seed)
    areas = np.repeat(1 / size, 2)
    counts = (122 * areas / areas.sum()).astype(int) + 1
    remainder = 128 - counts.sum()
    counts[np.argsort(-(122 * areas / areas.sum() % 1))[:remainder]] += 1
    faces = np.repeat(np.arange(6), counts)
    pts = rng.uniform(-.5, .5, (128, 3))
    pts[np.arange(128), faces // 2] = np.where(faces % 2, .5, -.5)
    return (pts * size)[rng.permutation(128)]


class BoxTracker:
    """Single grounded box at acquisition; track the locked shape in free 3-D."""

    def __init__(self, floor_z=0., max_age_s=.30):
        self.floor_z = float(floor_z)
        self.max_age_s = float(max_age_s)
        self.reset()

    def reset(self):
        self.last = None
        self.first = None
        self.local_surface = None
        self.last_good_time = None
        self.last_time = None
        self.target = None

    def update(self, rgb, depth_m, cam_xyz, cam_rotation, fovy_deg, time_s):
        """Return fresh estimate, briefly held estimate with age, or None."""
        if not np.isfinite(time_s) or (self.last_time is not None and time_s < self.last_time):
            raise ValueError("RGB-D times must be finite and monotonic within each episode")
        self.last_time = time_s
        rgb, depth = np.asarray(rgb), np.asarray(depth_m)
        if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or not 0 < fovy_deg < 180:
            raise ValueError("Expected aligned H×W RGB-D with a valid vertical field of view")
        visible = _visible_surface(rgb, depth, np.asarray(cam_xyz),
                                   np.asarray(cam_rotation), fovy_deg)
        pose = None
        if visible is not None:
            if self.last is None:
                pose = _initial_pose(*visible, self.floor_z)
            else:
                pose = _update_pose(*visible[:3], self.last)
        if pose is None:
            if self.last is None or time_s - self.last_good_time > self.max_age_s:
                return None
            return replace(self.last, age_s=time_s - self.last_good_time, fresh=False)
        center, rotation, size = pose
        if self.local_surface is None:
            self.local_surface = _surface(size, seed=0)
        cloud = (self.local_surface @ rotation.T + center).astype(np.float32)
        self.last = BoxEstimate(center, rotation, size, cloud, 0., True)
        self.last_good_time = time_s
        if self.first is None:
            self.first = self.last
        return self.last

    def set_target(self, displacement_xy, clearance_m, yaw_delta=0.):
        """Explicitly issue a goal relative to the acquired shape in world metres."""
        delta = np.asarray(displacement_xy, dtype=float)
        if delta.shape != (2,) or not np.all(np.isfinite([*delta, clearance_m, yaw_delta])) or clearance_m < 0:
            raise ValueError("Goal requires finite world XY displacement, yaw and nonnegative clearance")
        if self.first is None:
            raise RuntimeError("Acquire a complete visual box estimate before issuing a goal")
        c, s = np.cos(yaw_delta), np.sin(yaw_delta)
        yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        rotation = yaw @ self.first.rotation
        size = self.first.size
        center = np.r_[self.first.center[:2] + delta,
                       self.floor_z + clearance_m + np.abs(rotation[2]) @ size / 2]
        self.target = (_surface(size, seed=1) @ rotation.T + center).astype(np.float32)
        return self.target.copy()
