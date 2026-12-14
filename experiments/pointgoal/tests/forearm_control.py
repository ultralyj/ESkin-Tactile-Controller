"""Check the D435 Cartesian control point against independent MuJoCo surface rays."""
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from tacdex.cartesian import CartesianObservation
from tacdex.cloud import encode_pair, surface
from tacdex.deployment import ARMOR_CARRY_POSE, ARMOR_TRAIN_POSE, CARRY_PROFILE
from tacdex.env import BoxEnv
from tacdex.model import ARMS, build_model


class ForearmControlTests(unittest.TestCase):
    def test_armored_observation_and_reward(self):
        model, _ = build_model()
        home = torch.zeros(12)
        observer = CartesianObservation(2, "cpu", model, home, torch.tensor(model.actuator_ctrlrange[2:]))
        observer.use_grasp_profile(CARRY_PROFILE)
        profiles = torch.tensor([ARMOR_TRAIN_POSE, ARMOR_CARRY_POSE])
        observer.use_armor(profiles)

        # The independent ray only sees the selected forearm's structural collision hulls.
        mask = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        pos, rot, truth, inverse_jacobians = [], [], [], []
        data = mujoco.MjData(model)
        q = torch.tensor([[.12, -.8, -.6, .49, -.35, .15, -.17, -.7, -.5, -.3, .8, -.19],
                          [-.31, -.4, -.8, .65, .52, -.1, .32, -.6, -.9, -.7, -1., .42]])
        arm_bodies = [model.body(f"{s}_link{k}").id for s in "lr" for k in (4, 6)]
        for i, depth in enumerate(profiles[:, 0].tolist()):
            data.qpos[2] = .25
            for name, angle in zip(ARMS, q[i]):
                data.joint(name).qpos[:] = angle.item()
            mujoco.mj_forward(model, data)
            pos.append(data.xpos.copy())
            rot.append(data.xmat.reshape(-1, 3, 3).copy())
            expected = []
            inverse_by_side = []
            for side in "lr":
                prefix = f"contact_{side}_RML63-B-D435_bottom"
                model.geom_group[:] = [int(model.geom(g).name.startswith(prefix)) for g in range(model.ngeom)]
                model.geom_rgba[model.geom_group == 1, 3] = 1.  # mj_ray skips invisible hulls.
                link = model.body(f"{side}_link4").id
                r = rot[i][link]
                start = pos[i][link] + r @ [0., -.4, -depth]
                direction = r[:, 1].copy()
                hit = np.array([-1], dtype=np.int32)
                distance = mujoco.mj_ray(model, data, start, direction, mask, True, -1, hit)
                self.assertGreaterEqual(distance, 0)
                self.assertTrue(model.geom(hit[0]).name.startswith(prefix))
                point = start + distance * direction
                expected.append(point)
                translation = np.empty((3, model.nv))
                wrist_rotation = np.empty_like(translation)
                mujoco.mj_jac(model, data, translation, None, point, link)
                mujoco.mj_jacBody(model, data, None, wrist_rotation, model.body(f"{side}_link6").id)
                dofs = [model.joint(f"{side}_joint{k}").dofadr[0] for k in range(1, 7)]
                jac = np.vstack((translation[:, dofs], .14 * wrist_rotation[:, dofs]))
                inverse_by_side.append(np.linalg.solve(jac @ jac.T + .0008 * np.eye(6), jac).T)
            truth.append(expected)
            inverse_jacobians.append(inverse_by_side)

        physics = SimpleNamespace(pos=torch.tensor(np.stack(pos)).float(),
                                  rot=torch.tensor(np.stack(rot)).float())
        env = SimpleNamespace(p=physics, feedback=observer, arm_bodies=arm_bodies)
        indices = torch.tensor([1, 0])
        reward_points = BoxEnv._forearm_pads(env, indices)
        np.testing.assert_allclose(reward_points, np.asarray(truth)[[1, 0]], atol=1e-6)

        dims = torch.tensor([[.45, .35, .60]]).repeat(2, 1)
        current = surface(dims, generator=torch.Generator().manual_seed(42)) + torch.tensor([0., -.85, .05])
        cloud = encode_pair(current, current + torch.tensor([0., -.34, .2]))
        prop = torch.zeros(2, 47)
        prop[:, :12] = q
        prop[:, 32] = 1
        kine = observer.observe(cloud, prop)[2]
        np.testing.assert_allclose(kine[:, :6].reshape(2, 2, 3), truth, atol=1e-6)
        np.testing.assert_allclose(kine[:, 60:132].reshape(2, 2, 6, 6), inverse_jacobians,
                                   atol=2e-4, rtol=2e-4)
        self.assertTrue(torch.isfinite(kine).all())

        observer.use_armor(None)
        wrists = physics.pos[:, arm_bodies[1::2]]
        np.testing.assert_allclose(observer.observe(cloud, prop)[2][:, :6].reshape(2, 2, 3),
                                   wrists, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
