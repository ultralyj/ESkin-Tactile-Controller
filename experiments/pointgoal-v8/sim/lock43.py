"""4.3 Fixed-base, free-box lift scenes for the frozen 303-F interface."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET


from tacdex import model



def _parse(path):
    tree = ET.parse(path)
    if path.name != "robot_tactile.xml":
        return tree
    world = tree.find("worldbody")
    base = world.find("body[@name='base_link']")
    joint = base.find("freejoint[@name='mobile_base']")
    if joint is None or base.findall("joint"):
        raise ValueError("Unexpected base joint layout")
    # Weld base_link directly to world. Retain the original qpos/qvel layout
    # for checkpoints/replays via a completely disconnected, collision-free
    # inertial frame. It has no sensors or actuators and gravity is compensated
    # on this frame only. The real base pose is p.pos/rot[:, p.base].
    base.remove(joint)
    frame = ET.Element("body", name="fixed_reference", pos=base.get("pos"), gravcomp="1")
    ET.SubElement(frame, "freejoint", name="reference_layout")
    ET.SubElement(frame, "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
    world.insert(0, frame)
    return tree


@contextmanager
def fixed_model():
    """Wrap skin41.setup() only. Existing mobile models stay unchanged."""
    xml = SimpleNamespace(parse=_parse, SubElement=ET.SubElement, tostring=ET.tostring)
    with patch.object(model, "ET", xml):
        yield
