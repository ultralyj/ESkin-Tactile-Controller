"""Assemble the bin task around the shared mobile robot with its skin installed."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
from cases import apply_case


ROOT = Path(__file__).resolve().parent
ROBOT = ROOT.parents[1] / "mujoco"


def make_model(case=None):
    scene = ET.parse(ROBOT / "skin_scene.xml").getroot()
    compiler = scene.find("compiler")
    compiler.set("meshdir", str(ROBOT / "meshes"))
    compiler.set("inertiafromgeom", "auto")  # Infer only the new free bodies' inertias.
    world = scene.find("worldbody")
    world.remove(world.find("body[@name='skin_probe']"))
    objects = ET.parse(ROOT / "objects.xml").getroot()
    if case is not None:
        apply_case(objects, case)
    for wall in objects.findall("body[@name='bin']/geom"):
        wall.attrib.update(contype="5", conaffinity="1", rgba=".10 .56 .54 1")
    for wall in objects.findall("body[@name='receiver']/geom"):
        wall.set("rgba", ".27 .37 .56 1")
        wall.set("condim", "6")
        wall.set("friction", ".7 .005 .0015")
    # A dedicated collision bit lets task objects hit the visual hand envelopes,
    # including the wrist cameras, even where the robot's coarse capsules end.
    for geom in objects.iter("geom"):
        geom.set("conaffinity", str(int(geom.get("conaffinity", "1")) | 8))
    world.extend(objects)
    for geom in world.iter("geom"):
        if geom.get("name", "").startswith(("pad_left_lower_", "pad_right_lower_")):
            # Task-local compliance of the tactile surface under load.
            geom.set("solref", ".009 1")
            geom.set("solimp", ".90 .95 .001")
    for side in ("left", "right"):
        for link in ("link5", "link6", "camera_link"):
            name = f"{side[0]}_{link}"
            body = world.find(f".//body[@name='{name}']")
            ET.SubElement(body, "geom", name=f"guard_{name}", type="mesh", mesh=name,
                          contype="8", conaffinity="0", mass="0", group="3",
                          rgba="0 0 0 0")
    return mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
