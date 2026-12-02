"""回归点云、目标更新、质量随机化及检查点滚动保留契约。"""

from pathlib import Path
import tempfile
import unittest

import torch
from tacdex.cloud import (
    box_rotation,
    errors,
    recover_box,
    score_template,
    surface,
    transform,
)
from tacdex.schedule import checkpoint_step, record_step


class CloudTests(unittest.TestCase):
    def test_sampling(self):
        """面概率服从面积，中点附近的解在两次取样间独立。"""
        g = torch.Generator().manual_seed(42)
        dims = torch.tensor([[0.45, 0.35, 0.60]])
        a = surface(dims, 40000, g)
        faces = (2 * a.abs() == dims[:, None]).float()
        expected = (1 / dims) / (1 / dims).sum(1, keepdim=True)
        self.assertTrue(torch.allclose(faces.mean(1), expected, atol=0.01))
        self.assertEqual(faces.sum().item(), 40000)
        self.assertFalse(
            torch.equal(surface(dims, generator=g), surface(dims, generator=g))
        )

    def test_orientation_and_recovery(self):
        """分数尊重箱体对称，外部目标不需要配对索引。"""
        dims = torch.tensor([[0.45, 0.35, 0.60]])
        g = torch.Generator().manual_seed(42)
        template = score_template(dims, g)
        rot = box_rotation(
            torch.tensor([0.31]), torch.tensor([-0.67]), torch.tensor([1.2])
        )
        origin = torch.tensor([[0.91, -0.42, 0.83]])
        target = transform(surface(dims, generator=g), origin, rot)
        pos, r = recover_box(target[0].numpy(), dims[0].numpy())
        current = transform(template, origin, rot)
        other = transform(
            template,
            torch.from_numpy(pos.astype("float32"))[None],
            torch.from_numpy(r.astype("float32"))[None],
        )
        self.assertLess(errors(current, other, 0.02)[0].item(), 1.0e-5)
        for signs in ((1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
            score = errors(
                current,
                transform(template * template.new_tensor(signs), origin, rot),
                0.02,
            )
            self.assertLess(score[0].item(), 1.0e-6)
        shifted = current + torch.tensor([0.6, 0.0, 0.0])
        self.assertGreater(errors(current, shifted, 0.02)[0].item(), 0.1)


class ScheduleTests(unittest.TestCase):
    def test_resumed_tracking_slots(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            folder = root / "checkpoints"
            sessions = [root / "wandb" / f"offline-run-{s}" / "files" for s in (1, 2)]
            for i in range(500, 3001, 500):
                checkpoint_step(folder, i, {"iteration": i}, sessions[int(i > 1500)])
            self.assertEqual(list((sessions[0] / "checkpoints").glob("*.pt")), [])
            self.assertEqual(
                sorted(torch.load(p)["iteration"] for p in folder.glob("*.pt")),
                [2000, 2500, 3000],
            )

    def test_retention_and_boundary(self):
        """检查累计步边界、最近三个检查点与 W&B 三个槽位。"""
        with tempfile.TemporaryDirectory() as t:
            ckpts = Path(t) / "checkpoints"
            wb = Path(t) / "tracking"
            for i in (0, 1, 499, 500, 999, 1000, 1499, 1500, 1999, 2000, 2500):
                result = checkpoint_step(ckpts, i, {"iteration": i}, wb)
                self.assertEqual(result is not None, i > 0 and i % 500 == 0)
            expected = [1500, 2000, 2500]
            for folder in (ckpts, wb / "checkpoints"):
                self.assertEqual(
                    sorted(torch.load(p)["iteration"] for p in folder.glob("*.pt")),
                    expected,
                )
            for i in (0, 1, 199, 201, 399, 401, 500):
                self.assertIsNone(record_step(t, i, None, None))


if __name__ == "__main__":
    unittest.main()
