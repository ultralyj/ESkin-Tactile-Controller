import unittest
import torch
import numpy as np

from . import face_measure as fm


def sample():
    rng = torch.Generator().manual_seed(8)
    xyz = torch.rand(5, 128, 3, generator=rng)-.5
    i = torch.arange(128)
    xyz[:, i, i%3] = .5-(i%2)
    xyz *= torch.tensor([.48, .33, .62])
    angle = torch.tensor([.2, -.3, 1.5, -2.7, 2.6])
    c, s = angle.cos(), angle.sin()
    x, y = xyz[:,:,0].clone(), xyz[:,:,1].clone()
    xyz[:,:,0] = c[:, None]*x-s[:, None]*y
    xyz[:,:,1] = s[:, None]*x+c[:, None]*y
    xy = torch.tensor([[.2,-1.],[-.3,-.52],[.12,.8],[-1.,-.3],[.7,.1]])
    xyz[:,:,:2] += xy[:,None]
    xyz[:,:,2] += .06
    cl = torch.cat((xyz, torch.zeros_like(xyz)),2).unsqueeze(1).repeat(1,2,1,1)
    return cl, xy, angle


class TestMeasurement(unittest.TestCase):
    def test_units_and_frame(self):
        cloud, xy, yaw = sample()
        features, floor, pos, pred = fm.inputs(cloud)
        self.assertEqual(features.shape, (len(cloud),fm.WIDTH))
        self.assertTrue(torch.isfinite(features).all())
        torch.testing.assert_close(xy, pos, atol=.003, rtol=0)
        self.assertLess(floor.abs().max().item(), .002)
        q = np.zeros((len(yaw),7))
        q[:,3] = 1.
        box = np.zeros((len(yaw),12))
        box[:,[3,6]] = torch.stack((yaw.cos(),yaw.sin()),1).numpy()
        box[:,:2] = xy.numpy()
        a,r = fm.error(pos.numpy(),pred.numpy(),q,box)
        self.assertLess(float(a.max()),.02)
        self.assertLess(float(r.max()),.003)

    def test_no_target_or_displacement_channel_leak(self):
        cloud = sample()[0]
        cmp = cloud.clone()
        cmp[:,1,:,:3] += 1.
        cmp[:,:,:,3:] = torch.randn_like(cmp[:,:,:,3:])
        for a,b in zip(fm.inputs(cloud),fm.inputs(cmp),strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_invalid_width(self):
        with self.assertRaises(ValueError):
            fm.inputs(torch.ones(1,2,128,3))
