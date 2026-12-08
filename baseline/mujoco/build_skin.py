"""Build an editable MJCF skin model from the original robot, its STLs and a chain map."""
import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent


def xyz(vec):
    return " ".join(f"{v:.8f}" for v in vec)


class Surface:
    def __init__(self, mesh):
        record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
        triangles = np.fromfile(mesh, dtype=record, offset=84)["vertices"].astype(float)
        self.a = triangles[:, 0]
        self.ab = triangles[:, 1] - self.a
        self.ac = triangles[:, 2] - self.a
        self.normal = np.cross(self.ab, self.ac)
        self.low, self.high = triangles.min(axis=1), triangles.max(axis=1)

    @lru_cache(maxsize=64)
    def section_outline(self, z):
        """Convex exterior of the horizontal STL slice, in counterclockwise order."""
        mask = (self.low[:, 2] <= z) & (self.high[:, 2] >= z)
        a = self.a[mask]
        vertices = (a, a + self.ab[mask], a + self.ac[mask])
        points = []
        for v, w in zip(vertices, vertices[1:] + vertices[:1]):
            crosses = (v[:, 2] > z) != (w[:, 2] > z)
            p, q = v[crosses], w[crosses]
            s = ((z - p[:, 2]) / (q[:, 2] - p[:, 2]))[:, None]
            points.extend(map(tuple, np.round((p + s * (q - p))[:, :2], 7)))
        ordered = sorted(set(points))
        def half(sequence):
            hull = []
            for p in sequence:
                while len(hull) > 1:
                    u, v = hull[-2:]
                    if (v[0]-u[0])*(p[1]-u[1]) > (v[1]-u[1])*(p[0]-u[0]):
                        break
                    hull.pop()
                hull.append(p)
            return hull[:-1]
        polygon = half(ordered) + half(reversed(ordered))
        p = np.array(polygon)
        edges = np.roll(p, -1, axis=0) - p
        lengths = np.linalg.norm(edges, axis=1)
        arc = np.r_[0., np.cumsum(lengths)]
        cross = np.flatnonzero((p[:, 0] > 0) != (np.roll(p[:, 0], -1) > 0))
        fractions = -p[cross, 0] / edges[cross, 0]
        y = p[cross, 1] + fractions * edges[cross, 1]
        centre = arc[cross] + fractions * lengths[cross]
        return p, edges / lengths[:, None], arc, centre[y.argmin()], centre[y.argmax()]

    def outline_point(self, face, z, offset):
        points, tangents, arc, front, back = self.section_outline(round(z, 8))
        distance = ((front if face == "front" else back) + offset) % arc[-1]
        edge = np.searchsorted(arc, distance, side="right") - 1
        tangent = tangents[edge]
        xy = points[edge] + (distance - arc[edge]) * tangent
        return np.r_[xy,z], np.array([tangent[1], -tangent[0], 0.])

    def torso_point(self, face, z, offset):
        return self.outer_point(*self.outline_point(face,z,offset))

    def shell_point(self, face, z, offset):
        # A flexible board spans screw holes and ventilation slots. Use the
        # supporting exterior contour and its longitudinal slope at this cell.
        p, normal = self.outline_point(face,z,offset)
        up = self.outline_point(face,z+.0005,offset)[0]
        down = self.outline_point(face,z-.0005,offset)[0]
        normal[2] = -normal[:2] @ (up-down)[:2] / .001
        return p, normal / np.linalg.norm(normal)

    @lru_cache(maxsize=1024)
    def board_strip(self, face, centre_z, offset, half_span):
        # The board bridges narrow grooves. Fit each lengthwise strip over the
        # board span, then displace it just enough to clear the sampled shell.
        dz = np.linspace(-half_span,half_span,13)
        pairs = [self.outline_point(face,centre_z+s,offset) for s in dz]
        pts = np.array([p for p,_ in pairs])
        normal = np.median([n for _,n in pairs],axis=0)
        normal /= np.linalg.norm(normal)
        tangent = dz @ pts / (dz @ dz)
        mid = pts.mean(axis=0)
        mid += normal * np.max((pts-mid-dz[:,None]*tangent) @ normal)
        normal[2] = -normal[:2] @ tangent[:2]
        return mid,tangent,normal/np.linalg.norm(normal)

    def centre_section(self, origin, axis):
        # Forearm shells curve away from the straight joint-to-joint line.
        mask = (self.low[:, axis] <= origin[axis]) & (self.high[:, axis] >= origin[axis])
        if not mask.any():
            raise ValueError(f"Mount outside link at {xyz(origin)}")
        centre = (self.low[mask].min(axis=0) + self.high[mask].max(axis=0)) / 2
        centre[axis] = origin[axis]
        return centre

    def outer_point(self, origin, direction):
        # Intersect a line with the triangles and select its outermost surface.
        fixed = np.flatnonzero(np.abs(direction) < 1e-10)
        keep = np.ones(len(self.a), dtype=bool)
        for axis in fixed:
            keep &= (self.low[:, axis] <= origin[axis] + 1e-8) & (self.high[:, axis] >= origin[axis] - 1e-8)
        a, ab, ac = self.a[keep], self.ab[keep], self.ac[keep]
        h = np.cross(direction, ac)
        det = np.einsum("ij,ij->i", ab, h)
        good = abs(det) > 1e-13
        divisor = np.where(good, det, 1)
        s = origin - a
        u = np.einsum("ij,ij->i", s, h) / divisor
        q = np.cross(s, ab)
        v = (q @ direction) / divisor
        t = np.einsum("ij,ij->i", ac, q) / divisor
        hits = good & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0000001)
        if not hits.any():
            raise ValueError(f"Mount ray missed STL at {xyz(origin)} along {xyz(direction)}")
        i = int(np.argmax(np.where(hits, t, -np.inf)))
        n = self.normal[np.flatnonzero(keep)[i]]
        n = n / np.linalg.norm(n)
        if n @ direction < 0:
            n = -n
        return origin + t[i] * direction, n


def mount_ray(chain, seq, cell, cfg, rotation):
    # PCB U1_cell1..16: X changes every four cells, Y every cell.
    pitch = cfg["pitch_m"]
    across, along = (np.array(divmod(cell - 1, 4)) - 1.5) * pitch
    distance = seq * cfg["board_spacing_m"] + along
    if "chest_x_m" in chain:
        return (np.array([chain["chest_x_m"] + across, 0, cfg["chest_start_z_m"] + distance]),
                np.array([0., -1., 0.]))
    upper = chain["link"].endswith("2")
    axis = np.array([1., 0., 0.]) if upper else np.array([0., 0., -1.])
    centre = np.array([0., 0., -0.087]) if upper else np.array([0., -0.029, 0.])
    distance += cfg["upper_start_m" if upper else "lower_start_m"]
    # Robot left is +X at rest. Remove the component along the arm.
    outward = rotation.T @ np.array([1. if chain["link"].startswith("l") else -1., 0., 0.])
    outward -= axis * (outward @ axis)
    outward /= np.linalg.norm(outward)
    angle = math.radians(chain["angle_deg"]) + across / (0.039 if upper else 0.032)
    normal = outward * math.cos(angle) + np.cross(axis, outward) * math.sin(angle)
    return centre + distance * axis, normal


def add_board_surface(asset, link_body, name, points, normals):
    """Render a thin, noncolliding carrier following this board's 4 by 4 grid."""
    grid = (np.array(points) + .0024 * np.array(normals)).reshape(4, 4, 3)
    for axis in (0, 1):
        rows = np.swapaxes(grid, 0, axis)
        rows = np.concatenate(([rows[0] + .25 * (rows[0]-rows[1])], rows,
                               [rows[-1] + .25 * (rows[-1]-rows[-2])]))
        grid = np.swapaxes(rows, 0, axis)
    outer = grid.reshape(-1, 3)
    directions = np.pad(np.array(normals).reshape(4, 4, 3), ((1,1),(1,1),(0,0)), mode="edge")
    inner = outer - .0012 * directions.reshape(-1,3)
    triangles = []
    for i in range(5):
        for j in range(5):
            a = i*6+j
            triangles.extend([(a,a+6,a+7),(a,a+7,a+1)])
    if np.dot(np.cross(outer[6]-outer[0], outer[7]-outer[0]), normals[0]) < 0:
        triangles = [(c,b,a) for a,b,c in triangles]
    boundary = set()
    for a,b,c in triangles:
        for u,v in ((a,b),(b,c),(c,a)):
            if (v,u) in boundary:
                boundary.remove((v,u))
            else:
                boundary.add((u,v))
    faces = triangles + [(c+36,b+36,a+36) for a,b,c in triangles]
    for u,v in sorted(boundary):
        faces.extend([(v,u,u+36),(v,u+36,v+36)])
    ET.SubElement(asset, "mesh", name=name, vertex=xyz(np.vstack((outer,inner)).ravel()),
                  face=" ".join(str(idx) for tri in faces for idx in tri))
    ET.SubElement(link_body, "geom", name=name, type="mesh", mesh=name, mass="0",
                  contype="0", conaffinity="0", rgba=".32 .68 .71 1", group="2")


def attach_shells(robot, bodies, data, cfg):
    assets, surfaces, mounts = robot.find("asset"), {}, {}
    collision = json.loads((ROOT/"arm_shell_collision.json").read_text())
    for lane, mount in cfg["arm_shells"].items():
        part = mount["part"]
        upper = lane.startswith("upper")
        if part not in surfaces:
            surfaces[part] = Surface(ROOT / "meshes" / (part+".STL"))
            ET.SubElement(assets, "mesh", name=part, file=part+".STL")
            for k,vertices in enumerate(collision[part]):
                ET.SubElement(assets,"mesh",name=f"{part}_hull{k}",vertex=xyz(np.ravel(vertices)))
        for side,prefix in (("left","l"),("right","r")):
            shell = f"{prefix}_{part}"
            if shell not in bodies:
                link = prefix + ("_link2" if upper else "_link4")
                base, parent = data.body(prefix+"_base_link"), data.body(link)
                base_rot, parent_rot = (b.xmat.reshape(3,3) for b in (base,parent))
                rotation = parent_rot.T @ base_rot
                offset = [-.086 if upper else -.017,0,cfg["cad_to_arm_base_z_m"]]
                origin = parent_rot.T @ (base.xpos + base_rot @ offset - parent.xpos)
                body = ET.SubElement(bodies[link], "body", name=shell, pos=xyz(origin),
                                     xyaxes=xyz(np.r_[rotation[:,0],rotation[:,1]]))
                ET.SubElement(body,"geom",name="cover_"+shell,type="mesh",mesh=part,
                              contype="0",conaffinity="0",mass="0",group="2",rgba=".64 .65 .69 1")
                for k in range(len(collision[part])):
                    ET.SubElement(body,"geom",name=f"contact_{shell}_{k}",type="mesh",mesh=f"{part}_hull{k}",
                                  contype="0",conaffinity="4",mass="0",group="3",rgba="0 0 0 0")
                bodies[shell] = body
            mounts[side+"_"+lane] = bodies[shell], surfaces[part], mount
    return mounts


def build(common=False):
    config = "skin_recording_layout.json" if common else "skin_mounts.json"
    cfg = json.loads((ROOT / config).read_text(encoding="utf-8"))
    robot = ET.parse(ROOT / "robot.xml").getroot()
    scene = ET.parse(ROOT / "scene.xml").getroot()
    for tag in ("asset", "worldbody"):
        robot.find(tag).extend(scene.find(tag))
    for tag in ("statistic", "visual"):
        robot.append(scene.find(tag))
    robot.set("model", "mobile_dual_arm_skin")
    sensors = ET.SubElement(robot, "sensor")
    bodies = {b.get("name"): b for b in robot.iter("body")}
    reference = mujoco.MjModel.from_xml_path("scene.xml")
    data = mujoco.MjData(reference)
    mujoco.mj_forward(reference, data)
    mounts = attach_shells(robot,bodies,data,cfg) if cfg.get("arm_shells") else {}
    surfaces = {}
    for chain in cfg["chains"]:
        if common and not chain["common"]:
            continue
        link = chain["link"]
        shell = mounts.get(chain["name"])
        host = shell[0] if shell else bodies[link]
        if not shell and link not in surfaces:
            surfaces[link] = Surface(ROOT / "meshes" / (link + ".STL"))
        rot = data.body(link).xmat.reshape(3, 3)
        columns = chain.get("columns")
        for seq in range(len(columns) if columns is not None else chain["count"]):
            points, normals = [], []
            for cell in range(1, 17):
                name = f"{chain['name']}_s{seq}_c{cell:02}"
                if shell:
                    _, surface, mount = shell
                    across, along = (np.array(divmod(cell-1,4))-1.5)*cfg["pitch_m"]
                    if chain["link"].endswith("4"):
                        along = -along
                    mid,tangent,normal = surface.board_strip(mount["face"],mount["centres_z_m"][seq],
                                                            mount["offset_m"]+across,1.5*cfg["pitch_m"])
                    point = mid + tangent*along
                elif columns is not None:
                    across, along = (np.array(divmod(cell - 1, 4)) - 1.5) * cfg["pitch_m"]
                    offset = columns[seq] * cfg["torso_column_spacing_m"] + across
                    point, normal = surfaces[link].torso_point(chain["face"], chain["height"] + along, offset)
                else:
                    origin, outward = mount_ray(chain, seq, cell, cfg, rot)
                    if "angle_deg" in chain:
                        origin = surfaces[link].centre_section(origin, 0 if link.endswith("2") else 2)
                    point, normal = surfaces[link].outer_point(origin, outward)
                points.append(point)
                normals.append(normal)
                # Separate rigid, massless child bodies isolate native touch attribution.
                patch = ET.SubElement(host, "body", name=name, pos=xyz(point + 0.001 * normal),
                                      zaxis=xyz(normal))
                color = "0.08 0.74 0.68 1" if common else ".025 .32 .33 1"
                ET.SubElement(patch, "geom", name="pad_" + name, type="sphere", size=".0045",
                              mass="0", contype="0", conaffinity="4", priority="1",
                              solref=".10 1", solimp=".50 .80 .004", rgba=color)
                ET.SubElement(patch, "site", name=name, type="sphere", size=".0055", rgba="0 0 0 0")
                ET.SubElement(sensors, "touch", name=name, site=name)
            if not common:
                add_board_surface(robot.find("asset"), host, f"board_{chain['name']}_s{seq}", points, normals)
    probe = ET.SubElement(robot.find("worldbody"), "body", name="skin_probe", mocap="true", pos="0 -1 1")
    ET.SubElement(probe, "geom", name="probe_tip", type="sphere", size=".008", contype="4",
                  conaffinity="0", rgba="1 .52 .08 1")
    path = ROOT / ("skin_common32.xml" if common else "skin_scene.xml")
    ET.indent(robot, space="  ")
    robot_xml = ET.tostring(robot, encoding="utf-8", xml_declaration=True)
    # Compile before replacing the previous scene. Relative mesh paths resolve in ROOT.
    model = mujoco.MjModel.from_xml_string(robot_xml.decode())
    if model.nsensor != len(sensors):
        raise RuntimeError("Sensor count mismatch")
    path.write_bytes(robot_xml)
    print(f"{path.name}: {model.nsensor // 16} boards, {model.nsensor} touch channels")


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common32", action="store_true", help="build only the shared experiment channels")
    build(parser.parse_args().common32)
