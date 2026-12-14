"""v2.2.5 · Synthetic 2 ms contact replay and 50 Hz reset tests."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from tacdex.edge import accumulate_edge, observe


class EdgeTests(unittest.TestCase):
    def test_substeps_against_offline(self):
        # Two worlds, one translated and pitched. Local xyz and forces are
        # specified independently of the online world-to-body transform.
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        origin = np.array([[0., 0., 0.], [1.2, -.7, .5]])
        rotation = np.array([np.eye(3), [[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]]])
        half = np.array([[.2, .25, .3], [.25, .2, .35]])
        # (world, armor group, local point, normal force, expected face)
        contacts = [
            (0, 0, [-.2, 0., .27], 3., 0), (0, 2, [-.2, .1, .22], 5., 0),
            (0, 0, [0., .25, .14], 6., 3), (0, 1, [.2, 0., .25], 8., 1),
            (1, 3, [0., -.2, .32], 9., 2), (1, 2, [0., .2, .24], 4., 3),
            (1, 0, [0., 0., .35], 20., None), (1, 1, [0., 0., -.35], 30., None),
            (0, 5, [-.2, 0., .1], 40., None), (0, 8, [.2, 0., .2], 50., None),
            (0, 3, [.2, 0., .18], .0005, None), (1, 0, [.25, 0., .1], 0., None),
        ]

        def arr(data, dtype):
            return wp.array(np.asarray(data), dtype=dtype, device=device)

        n = len(contacts)
        sums = wp.zeros((2, 4, 8), dtype=float, device=device)
        expected = np.zeros((2, 4, 8))
        for step in range(10):
            origin[:, 0] += .002
            points, pairs, worlds = [], [], []
            force = np.zeros((2, n))
            for i, (w, group, point, load, face) in enumerate(contacts):
                points.append(origin[w] + rotation[w] @ point)
                pairs.append([group, 9] if i % 2 else [9, group])
                worlds.append(w)
                force[w, i] = load * (1 + step / 10)
                if face is not None:
                    impulse = .002 * force[w, i]
                    expected[w, group, face] += impulse
                    expected[w, group, 4 + face] += impulse * (half[w, 2] - point[2])
            wp.launch(
                accumulate_edge, n,
                [arr([n], int), arr(pairs, wp.vec2i), arr(worlds, int), arr(points, wp.vec3),
                 arr(np.arange(n)[:, None], int), arr(force, float), arr(np.arange(10), int),
                 arr(origin[:, None, :], wp.vec3), arr(rotation[:, None, :, :], wp.mat33),
                 arr(np.repeat(half[:, None, :], 10, axis=1), wp.vec3), 9, 0, .002, sums],
                device=device,
            )
        raw = sums.numpy()
        np.testing.assert_allclose(raw, expected, rtol=2e-6, atol=1e-7)
        p = SimpleNamespace(edge=SimpleNamespace(tensor=torch.from_numpy(raw)))
        edge, face, loads = observe(p, torch.ones(2), torch.zeros(2, 8),
                                   torch.zeros(2, 2, dtype=torch.long))
        self.assertEqual(face.tolist(), [[1, 2], [4, 3]])
        torch.testing.assert_close(edge[:, :2], torch.tensor([[.06125, .05], [.11, .03]]))
        torch.testing.assert_close(loads, .029 * torch.tensor([[3., 8., 5., 0.], [0., 0., 4., 9.]]))
        self.assertFalse(edge[:, 6:].any())

    def test_rate_reset_switch_and_recovery(self):
        raw = torch.zeros(3, 4, 8)
        raw[:, :2, 0] = 1.
        raw[:, :2, 4] = .03
        p = SimpleNamespace(edge=SimpleNamespace(tensor=raw))
        first, face, _ = observe(p, torch.ones(3), torch.zeros(3, 8),
                                 torch.zeros(3, 2, dtype=torch.long))
        raw[0, 0, 4] = .02
        raw[0, 1, 4] = .04
        raw[1, :2] = 0.
        raw[1, 0, 1] = 1.
        raw[1, 0, 5] = .05
        edge, face, load = observe(p, torch.tensor([2, 2, 0]), first, face)
        torch.testing.assert_close(edge[0], torch.tensor([.02, .04, .5, -.5, 1., 1., 1., 1.]))
        torch.testing.assert_close(edge[1], torch.tensor([.05, 0., 0., 0., 1., 0., 0., 0.]))
        self.assertEqual(face.tolist(), [[1, 1], [2, 0], [0, 0]])
        self.assertFalse(edge[2].any() or load[2].any())
        raw[1, 1, 0] = 1.
        raw[1, 1, 4] = .025
        restored, _, _ = observe(p, torch.tensor([3, 3, 1]), edge, face)
        self.assertEqual(restored[:, 6:].tolist(), [[1., 1.], [1., 0.], [0., 0.]])
        self.assertFalse(restored[:, 2:4].any())


if __name__ == "__main__":
    unittest.main()
