# 双臂点云控制进展 · V8.0、V8.3、V8.7

2026 年 12 月 17 日 · 归档版 1.0 · 固定底盘近场仿真

双臂已能按目标点云完成小幅四向平移、随机方向水平平移和部分旋转。箱子偏航通过 **72/72**，圆筒倾斜通过 **36/72**，圆筒反向仍未成功。电子皮肤接触产生的向上支撑力还在调整。上举时，双臂在末秒平均分担了箱子约 **84%** 的重量，48 次上举均未离开支撑面。

[双侧接触](v8.0/contact.jpg) · [四向平移](v8.3/replay/v83_xy.mp4) · [随机方向平移](v8.7/replay/v87_xy.mp4) · [偏航与倾斜](v8.7/replay/v87_turn.mp4) · [上举未离台](v8.7/replay/v87_lift.mp4)

## 三个阶段

| 选用权重 | 累计策略更新 | 独立评测 |
|---|---:|---|
| [8.0 第 16 轮](v8.0/verification.json) | 1,216 | 箱子、圆筒和球各 128/128 保持双侧皮肤接触，合计 [384/384](v8.0/results/contact/summary.json)。此阶段只测原地接触。 |
| [8.3 surface 第 48 轮](v8.3/verification.json) | 17,368 | 水平四向平移 10 mm，箱子 127/128、圆筒 127/128、球 128/128，共 [382/384](v8.3/results/axes/response.json)。上举 0/96。 |
| [8.7 pose 第 72 轮](v8.7/verification.json) | 36,961 | 四向 10 mm [192/192](v8.7/results/axes/response.json)。水平方向随机采样，8–12 mm [285/288](v8.7/results/ring/response.json)，12–18 mm [272/288](v8.7/results/farther/response.json)。另测 [±2.75° 旋转](v8.7/results/turn/response.json)。 |

**目标点云起了什么作用？** 以相同初态交换目标点云，仍按原目标计分。8.7 四向平移从 192/192 降至 0/192，箱子偏航从 72/72 降至 0/72，圆筒倾斜从 36/72 降至 0/72。正常目标下，圆筒正向 36/36、反向 0/36。球只测平移。

**电子皮肤起了什么作用？** 8.0 触觉清零后持续接触降至 128/384，跨场景打乱后为 28/384。8.3 四向平移清零后为 297/384，打乱后为 354/384。几何间隙等信号依然可用，部分场景清零后也能成功。

## 上举还差多少

8.7 的上举目标为 10 mm。每种物体各测 16 次，每次 5 秒。下表按末秒 50 拍计算两臂皮肤垫竖直合力占各自重力的比例，再对场景取平均。物体倾斜也会抬高中心，因此另查底部净空和支撑面接触。

| 物体 | 双臂平均承重 | 全程仍有支撑面接触 | 上举成功 |
|---|---:|---:|---:|
| 箱子 | 84.06% | 16/16 | 0/16 |
| 圆筒 | 82.99% | 16/16 | 0/16 |
| 球 | 5.06% | 16/16 | 0/16 |

[分组统计](v8.7/results/metrics.csv)中的 `axes / normal / +z` 对应上表。[逐拍数据](v8.7/results/axes/)中的 `*_lift.npz` 保存了质量、两侧竖直力、净空、支撑面接触和原场景编号。48 条轨迹共 12,000 拍，支撑面接触始终存在。

## 适用范围与判据

- 每版用一个 PPO 教师网络控制三种物体，每 20 ms 输出 12 个双臂关节增量，统一限幅为每拍 ±0.006 rad。初始双臂已靠近物体。当前和目标点云各有 128 个对应表面点。
- 三版还读取关节状态、物体速度和皮肤间隙等额外信息。8.7 还用到质量、净空和竖直受力等仿真量。以上只计入教师实验，纯点云加皮肤的策略、真实相机遮挡和真机能力仍待验证。仿真器对部分圆柱碰撞组合每对最多生成一个接触点。
- 8.0 要求最后 3 秒连续双侧接触，每秒至少 12 次新触觉读数有效。平移要求末秒双侧接触、新读数达标、每拍中心和点云误差均小于 5 mm，并通过全程碰撞等检查。严格旋转还要求末秒每拍角误差小于 1°。上举还要求末秒每拍底部净空超过 5 mm 且支撑面无接触。

## 如何核验

本次用归档权重和原种子[重新运行仿真](recheck.json)。8.7 箱子、圆筒和球的末秒平均承重分别为 84.02%、82.99%、5.06%，上举仍为 0/48。8.3 正常四向平移仍为 382/384。两项触觉对照各有 1 例的总数差异，跨场景打乱由 354/384 变为 355/384，同一起点交换相反方向的触觉由 292/384 变为 291/384。上表保留原评测值。

在本目录运行 `python verify.py`，只需要 PyTorch 和 NumPy。它核对 [SHA-256 清单](SHA256SUMS)、训练权重指纹和导出模型的样例输出，再从逐例指标复算表中成绩。回放是选例，旁边的同名 JSON 给出场景编号。完整评测包括所有失败样本的指标。

本机环境为 Python 3.12.8、PyTorch 2.9.1+cu130、NumPy 2.5.5。仿真另用 MuJoCo 3.11.0、MuJoCo Warp 3.11.0、Warp 1.18.0 和 RTX 4060 Laptop。以下命令使用新的输出目录。

```sh
python v8.3/training/test_teacher.py
python v8.7/training/test_teacher.py
python v8.0/evaluation/evaluate.py v8.0/teacher.pt runs/contact --task contact --n 128 --seed 808001 --length 250 --modes normal zero shuffle --save stats
python v8.3/evaluation/evaluate.py v8.3/teacher.pt runs/axes83 --task pairs --n 192 --seed 809620 --length 250 --dr 1 --round_jitter 5 --modes normal wrong zero shuffle opposite_touch --save stats
python v8.7/evaluation/evaluate.py v8.7/teacher.pt runs/axes87 --task pairs --n 96 --seed 809660 --length 250 --dr 1 --round_jitter 5 --modes normal wrong --save normal
python v8.7/evaluation/evaluate.py v8.7/teacher.pt runs/ring --task ring --n 96 --seed 809670 --length 250 --dr 1 --round_jitter 5 --modes normal wrong --save stats
python v8.7/evaluation/evaluate.py v8.7/teacher.pt runs/farther --task ring --distance .015 --n 96 --seed 809690 --length 250 --dr 1 --round_jitter 5 --modes normal wrong --save stats
python v8.7/evaluation/evaluate.py v8.7/teacher.pt runs/turn --task turn --n 72 --seed 809720 --length 250 --dr 1 --round_jitter 5 --pressure --modes normal wrong --save stats
```

## 归档说明

- 每版的 `training/` 保留对应组的训练代码、配置和完整日志，`finished.json` 是训练结束时的数据。表中使用经评测的指定轮次。8.0 从零开始，后续训练沿用其第 24 轮。8.3 和 8.7 分别从 8.2、8.5 续训，选中轮次分别新增 4,114 和 7,351 次策略更新。详见[权重来源](v8.7/lineage.json)。本包仅保留三份选定权重，逐阶段从头复训还需上游检查点。
- `evaluation/` 保留复测入口，8.0、8.3、8.7 对应评测器版本分别为 8.0.1、8.4、8.8。远距离组采样时评测代码增加了一项默认关闭的奖励，三个差异文件存放在 [source_changes](v8.7/results/farther/source_changes/)。评测器版本与权重版本分开记录。
- `sim/` 提供共用场景、网格和仿真模块。归档时调整了资源相对路径，固定基座模块只保留场景构建部分。权重按 CPU 可读格式重新保存，导出模型移除带本机路径的调试信息。每版 `verification.json` 同时保留原始文件和归档文件的摘要，网络参数指纹保持一致。
