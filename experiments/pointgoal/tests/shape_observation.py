"""校验点云拟合不使用评分点及位姿标签。"""
import torch

from tacdex.cloud import box_rotation, surface, transform
from tacdex.geometry import box_features


def verify():
    """检查独立采样、任意旋转、平移及乱序下的中心和边长误差。"""
    rng = torch.Generator().manual_seed(42)
    n = 128
    size = torch.tensor([.45,.35,.60]) * (.9+.2*torch.rand(n,3,generator=rng))
    r = box_rotation(*(torch.rand(n,generator=rng)*6 for _ in range(3)))
    c = torch.rand(n,3,generator=rng)
    pts = torch.stack([transform(surface(size,generator=rng),c,r) for _ in range(2)],1)
    cloud = torch.cat((pts,torch.zeros_like(pts)),3)
    values = box_features(cloud).view(n,2,-1)
    print("中心误差与边长误差最大值（m）", (values[:,:,:3]-c[:,None]).abs().max().item(),
          (values[:,:,3:6]-size.sort().values[:,None]).abs().max().item())
    assert torch.allclose(values[:,:,:3],c[:,None],atol=.002)
    assert torch.allclose(values[:,:,3:6],size.sort().values[:,None],atol=.002)

if __name__=="__main__":
    verify()
