"""Phase 1 v1.0 · 以原生 MuJoCo 雅可比独立复核特权观测。"""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch

from .privileged import PRIV_DIM, privileged_features
from tacdex.cartesian import CartesianObservation
from tacdex.deployment import ARMOR_TRAIN_POSE, CARRY_PROFILE
from tacdex.model import ARMS, build_model


class PrivilegedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = build_model()

    def make_env(self, device="cpu"):
        model = self.model
        data = mujoco.MjData(model)
        data.qpos[3:7] = np.array([.5, -.5, .5, .5])
        data.qpos[-4:] = np.array([.5, .5, -.5, .5])
        data.qvel[:] = np.random.default_rng(42).normal(size=model.nv)
        mujoco.mj_forward(model, data)
        feedback = CartesianObservation(
            2, device, model, torch.zeros(12, device=device),
            torch.tensor(model.actuator_ctrlrange[2:], device=device),
        )
        feedback.use_grasp_profile(CARRY_PROFILE)
        feedback.use_armor(ARMOR_TRAIN_POSE)

        def batch(values):
            return torch.tensor(np.stack([values] * 2), device=device, dtype=torch.float32)

        mass = batch(model.body_mass)
        mass[1] *= 2
        p = SimpleNamespace(
            host=model,
            base=model.body("base_link").id,
            box=model.body("box").id,
            arm_v=[int(model.joint(name).dofadr[0]) for name in ARMS],
            pos=batch(data.xpos),
            rot=batch(data.xmat.reshape(-1, 3, 3)),
            v=batch(data.qvel),
            fields={"body_mass": mass},
            armor=SimpleNamespace(tensor=torch.zeros(2, 9, 2, device=device)),
        )
        p.armor.tensor[:, :2] = batch([[.8, .15], [.4, -.05]])
        return SimpleNamespace(
            p=p, feedback=feedback, cfg={"dt": .002, "decimation": 10},
            episode_length_buf=torch.ones(2, device=device, dtype=torch.long),
        ), data

    def test_pose_and_velocities_against_mujoco(self):
        env, data = self.make_env()
        p = env.p
        features = privileged_features(env)
        self.assertEqual(features.shape, (2, PRIV_DIM))
        self.assertTrue(torch.isfinite(features).all())

        def velocity(body, point):
            jacobian = np.empty((6, p.host.nv))
            mujoco.mj_jac(p.host, data, jacobian[:3], jacobian[3:], point, body)
            return jacobian @ data.qvel

        base_rot = data.xmat[p.base].reshape(3, 3)
        box_rot = data.xmat[p.box].reshape(3, 3)
        center = data.xpos[p.box]
        delta = velocity(p.box, center) - velocity(p.base, center)
        expected = np.r_[
            base_rot.T @ (center - data.xpos[p.base]),
            (base_rot.T @ box_rot).T[:2].flatten(),
            base_rot.T @ delta[:3], base_rot.T @ delta[3:],
        ]
        np.testing.assert_allclose(features[0, :15], expected, atol=2e-6)
        for i, side in enumerate("lr"):
            link = p.host.body(f"{side}_link4").id
            local = env.feedback.forearm_local[0, i].numpy()
            pad = data.xpos[link] + data.xmat[link].reshape(3, 3) @ local
            slip = velocity(p.box, pad)[2] - velocity(link, pad)[2]
            self.assertAlmostEqual(features[0, 19 + i].item(), slip, places=5)

    def test_load_units_no_contact_and_partial_reset(self):
        env, _ = self.make_env()
        env.p.armor.tensor[:, 2:] = 12.0
        expected = torch.tensor([.15, -.05, .8, .4]) / (.02 * 9.81)
        actual = privileged_features(env)
        torch.testing.assert_close(actual[0, 15:19], expected)
        torch.testing.assert_close(actual[1, 15:19], expected / 2)
        env.episode_length_buf[0] = 0
        env.p.armor.tensor[1, 1] = 0
        original = env.p.armor.tensor.clone()
        masked = privileged_features(env)
        self.assertEqual(masked[0, 15:].count_nonzero().item(), 0)
        self.assertEqual(masked[1, 20].item(), 0)
        torch.testing.assert_close(masked[1, 19], actual[1, 19])
        torch.testing.assert_close(masked, privileged_features(env))
        torch.testing.assert_close(env.p.armor.tensor, original)

    def test_missing_contact_monitor(self):
        env, _ = self.make_env()
        env.p.armor = None
        with self.assertRaisesRegex(ValueError, "armor"):
            privileged_features(env)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_parity(self):
        cpu, _ = self.make_env()
        gpu, _ = self.make_env("cuda:0")
        torch.testing.assert_close(privileged_features(gpu).cpu(), privileged_features(cpu))


if __name__ == "__main__":
    unittest.main()
