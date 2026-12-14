"""Analytic RGB-D and native-camera checks for the online box tracker."""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation

from tacdex.box_vision import BoxTracker, HeadRGBD


def depth_fixture(center, size, rotation, camera, look_at, height=130, width=200):
    """Ray-box intersection produces an image only; pose labels stay in the test."""
    z = np.asarray(camera) - look_at
    z /= np.linalg.norm(z)
    x = np.cross([0., 0., 1.], z)
    x /= np.linalg.norm(x)
    extrinsic = np.column_stack((x, np.cross(z, x), z))
    v, u = np.mgrid[:height, :width]
    fovy = 58.
    f = height / (2 * np.tan(np.deg2rad(fovy / 2)))
    rays = np.stack(((u+.5-width/2)/f, (height/2-v-.5)/f, -np.ones_like(v)), axis=-1)
    rays = rays @ extrinsic.T @ rotation
    origin = (camera - center) @ rotation
    rays[np.abs(rays) < 1.e-12] = 1.e-12
    a, b = (-size/2-origin)/rays, (size/2-origin)/rays
    front, back = np.minimum(a, b).max(2), np.maximum(a, b).min(2)
    visible = (front > 0) & (back >= front)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[visible] = [135, 78, 36]
    return rgb, np.where(visible, front, 4.), camera, extrinsic, fovy


def test_tracker():
    estimator = BoxTracker()
    size = np.array([.46, .36, .58])
    center = np.array([.22, -.97, .29])
    rotation = Rotation.from_euler("z", 28, degrees=True).as_matrix()
    camera = np.array([.04, -2.2, 1.48])
    first = depth_fixture(center, size, rotation, camera, center)
    blank = np.zeros_like(first[0])
    assert estimator.update(blank, *first[1:], 0.) is None
    eye_level = np.array([.00, -2., .29])
    assert estimator.update(*depth_fixture(center, size, rotation, eye_level, center), .01) is None
    estimate = estimator.update(*first, .02)
    assert estimate is not None and estimate.fresh
    np.testing.assert_allclose(estimate.center, center, atol=.012)
    np.testing.assert_allclose(np.sort(estimate.size), np.sort(size), atol=.018)
    np.testing.assert_allclose(estimate.rotation.T @ estimate.rotation, np.eye(3), atol=1e-5)
    target = estimator.set_target([.12, .8], .17, yaw_delta=.20)
    np.testing.assert_allclose(target[:, 2].min(), .17, atol=1e-5)
    assert target.shape == (128, 3)
    lifted = center + [.03, .025, .085]
    tilt = Rotation.from_euler("xy", [7., -4.], degrees=True).as_matrix()
    second = depth_fixture(lifted, size, tilt @ rotation, camera, lifted)
    tracked = estimator.update(*second, .12)
    assert tracked is not None and tracked.fresh
    np.testing.assert_allclose(tracked.center, lifted, atol=.016)
    assert abs(tracked.rotation[:, 2] @ tilt[:, 2]) > .998
    np.testing.assert_array_equal(tracked.size, estimate.size)
    np.testing.assert_array_equal(estimator.target, target)
    short = estimator.update(blank, *second[1:], .22)
    assert not short.fresh and abs(short.age_s - .1) < 1e-8
    assert estimator.update(blank, *second[1:], .6) is None
    # Resetting an episode must clear all target and history state.
    estimator.reset()
    assert estimator.first is None and estimator.target is None


def test_native():
    import mujoco

    from tacdex.model import ARMS, build_model

    model, _ = build_model(sensors=True)
    data = mujoco.MjData(model)
    data.qpos[[model.joint(k).qposadr[0] for k in ARMS]] = [
        -.55, -1.3, -1, 0, 0, 0, .55, -1.3, -1, 0, 0, 0]
    data.qpos[-7:-4] = [.05, -1.3, .30]
    data.qpos[-4:] = [np.cos(.13), 0, 0, np.sin(.13)]
    mujoco.mj_forward(model, data)
    with HeadRGBD(model) as head:
        estimate = BoxTracker().update(*head.read(data), 0.)
    assert estimate is not None
    np.testing.assert_allclose(estimate.center, data.qpos[-7:-4], atol=.025)
    np.testing.assert_allclose(np.sort(estimate.size), [.35, .45, .60], atol=.025)
    print("native centre (m), estimated dimensions (m):", estimate.center, estimate.size)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    test_tracker()
    if args.native:
        test_native()
    print("RGB-D box tracker checks passed.")
