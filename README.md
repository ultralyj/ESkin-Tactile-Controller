# TacDex · RML63 单箱 PPO

目标是让移动双臂机器人按照目标点云搬动地面的箱子。训练使用一个固定任务分布、种子 42、50 Hz 策略和 2 ms 物理步长。GPU 后端使用 MuJoCo Warp 3.11，参考轨迹由原生 MuJoCo 4.0.1 生成。铠甲接触外扩为 0 mm，启用多点 CCD。各碰撞形状对的接触点数取决于 Warp 支持的窄相位算法。

## 点云目标搬运与电子皮肤（12 月 7 日至 14 日）

[分支实验记录](experiments/pointgoal/README.md)收录新壳单箱的续训、点云学生和承重控制对照。点云学生已能从地面抬箱，在新行进组的 32 个空中任务中仍有 0 例干净送达。教师从地面复测 2,304 例，原反馈与双臂内收上托都只有 2 例在末段持稳。继续使用 303-F 做仿真对照。下文主线实验的模型、场景与评分保持原样。

## 前臂甲抱箱

当前搬运控制器用双侧前臂甲合抱箱面，腕部回折。控制点固定在 `link4` 的壳表面。策略输入为两份 128 点箱面云、上一拍动作和本体状态。接触审计以 2 ms 子步读取求解器的法向力、摩擦力，按碰撞几何区分左右前臂甲、左右上臂甲、躯干甲、腕端与相机、裸连杆、底盘与轮子、地面。腕端和底盘保留真实的刚体碰撞。

双侧臂甲当拍均受力时，训练奖励实际接触覆盖的箱面网格面积，以及悬空时盔甲提供的竖直支撑。网格边长约 16 mm，同一箱面格去重计数，面积是离散估计值。腕端首次受力超过 1 mN 或箱子接触底盘即结束训练回合。评估会继续运行，统计整回合的事件。末段位置修正根据点云位姿误差与双臂关节反馈生成。

从旧搬运策略继续训练并部署已冻结的抱持姿态，可在工程根目录执行

```bash
.venv/bin/python -m tacdex.train --armor-carry --envs 2048 --updates 500 \
  --resume runs/contact-transport-s42/deployment.json --out runs/armor-surface-s42
.venv/bin/python -m tacdex.deployment runs/armor-surface-s42/checkpoints/iter_0001500.pt \
  --armor --out runs/armor-surface-s42/deployment.json
.venv/bin/python -m tacdex.evaluate runs/armor-surface-s42/deployment.json \
  --split verification --out runs/armor-surface-s42/evaluation/verification
.venv/bin/python tests/audit_carry.py runs/armor-surface-s42/evaluation/verification
```

`BoxController("runs/armor-surface-s42/deployment.json")` 加载权重和经开发场景标定的抱持姿态。`armor_carry` 要求全程无底盘或腕端事件、箱底在同一段高于 5 cm 的空中运动里向目标净位移至少 0.5 m，几何误差连续 0.5 s 小于 2 cm。全部悬空控制周期中，双侧臂甲须同时受力至少 90% 的时间，盔甲须贡献至少 90% 的机器人法向冲量及至少 80% 的重力竖直冲量。独立轨迹复核另列 `armor_transport`，表示双侧臂甲连续受力、有效支撑时曾完成 0.5 m 净搬运。右侧回放特写用橙色标示当拍受力的盔甲组，力值为该 20 ms 控制周期的平均值。

### 盔甲搬运验证结果

种子 42 的旧搬运权重续训 500 轮至第 1500 轮。2048 个环境的端到端训练吞吐为 13,855 环境步/秒。下表各行只含从地面抱起、目标水平位移为 0.70–1.10 m 的搬运场景。原生与 Warp 固定场景使用相同的 8 个起点和目标。

| 控制器与场景 | 场景数 | 双臂甲持续承载并搬运 ≥0.5 m | 搬运并在 2 cm 内保持 0.5 s | 腕端受力回合 | 底盘碰箱回合 |
|---|---:|---:|---:|---:|---:|
| 旧腕部控制器，Warp verification | 32 | 0 | 0 | 32 | 1 |
| 臂甲控制器，Warp verification | 32 | 14 | 2 | 3 | 1 |
| 臂甲控制器，Warp unseen | 32 | 16 | 6 | 4 | 2 |
| 臂甲控制器，Warp fixed | 8 | 4 | 1 | 0 | 1 |
| 臂甲控制器，原生 MuJoCo 4.0.1 fixed | 8 | 4 | 1 | 1 | 1 |

前两组新控制器的随机留出集共 64 例，其中 31 例出现掉箱，0 例机器人侧翻。验证例 46 中，箱重 9.06 N，左右前臂甲平均向上支撑力分别为 3.81 N 与 5.15 N。腕端全程未检出载荷。双臂甲连续承载时向目标净移动 0.895 m，保持阶段最大误差 1.88 cm。成功轨迹的面积按去重面格估计，在这 8 个严格成功的随机留出例中平均为 5.10 cm²。

## 多物体与姿态随机化

`--multi-object` 将同一个 PPO 批次按 50% 长方体、25% 圆桶和 25% 球体分配，每种外形使用对应的 MuJoCo 刚体碰撞和均质惯量。三类物体共用策略和优化器。物体尺寸按标称外尺寸的 ±10% 随机化，圆桶直径及球体半径保持几何对称。质量按体积缩放，并叠加 0.65–1.45 倍的等效密度扰动。滑动、扭转和滚动摩擦按回合采样。双臂关节指令限速在标称值的 85%–115% 内随机化。训练或评估时可指定 `--com-shift .08`，使物体系三个方向的实际质心独立偏移，范围为对应外尺寸的 ±8%。碰撞外形与点云保持中心对齐，刚体质量矩阵和约束参考逆权重计入偏心。

`--adaptive` 使用从当前点云拟合的物体支撑轮廓选择进场面和抱持高度。`--task-residual` 可在现有臂甲策略上另起续训，让 PPO 修正甲片质心、压紧量以及转角。该运行还对连续双臂抱持离地过程中向目标搬运和持稳给予额外奖励。两种模式都以十二轴绝对目标角和底盘速度对外。训练样本覆盖直立、侧放、小幅初始倾斜，以及包括平移、倾斜和侧转的目标。箱体评分保留半圈对称。圆桶的轴向旋转和轴正负向属于几何等价目标，球体只按球心位移评分。

```bash
.venv/bin/python -m tacdex.train --multi-object --adaptive --envs 2048 --updates 500 \
  --resume runs/armor-surface-s42/deployment.json --out runs/domain-v1/adaptive-s42
.venv/bin/python -m tacdex.evaluate_domains runs/domain-v1/adaptive-s42/checkpoints/iter_0002000.pt \
  --kind cylinder --video --out runs/domain-v1/adaptive-s42/evaluation
PYTHONPATH=. .venv/bin/python tests/object_domains.py --gpu
```

`evaluate_domains` 默认对每种外形固定 160 个留出场景。逐例记录实际摩擦与关节限速、初始及目标姿态、腕端和底盘事件，以及离地后的最小对齐误差和最长持稳时间。箱体与桶按起始和目标姿态报告五组成绩。任一组球体的姿态变化都几何等价。每例同时报告双侧臂甲连续支撑的最大净搬运距离，以及按 0.5 m、2 cm、0.5 秒要求计算的完整成功。录像优先选取满足完整判据的案例。若同一批次只有支撑搬运成功，录像文件名使用 `transport`。

### 随机化箱子与圆桶的末段标定

第 1500 轮权重配合新的末段标定，在独立的 640 个随机物性箱子场景中严格通过 41 例，原始标定通过 26 例。按同一场景配对，有 21 例由失败变为通过、6 例反向变化。前者和后者分别记录 31 与 33 次箱体碰底盘，319 与 303 次掉箱。另一个 160 例随机物性箱子集从 3 例增到 7 例，同规模圆桶集从 6 例增到 9 例。在原始固定分布的 64 个箱子场景中，通过数由 8 例降为 6 例。90° 侧放起抱及从平地抱起球体仍未取得完整成功。

另在带质心偏移的独立留出集上对比同一套权重和两套标定。箱子严格通过从 6/320 增到 12/320，底盘事件由 24 次降到 17 次，掉箱从 157 次增到 163 次。圆桶严格通过从 5/320 增到 11/320，底盘事件为 56 次与 57 次。配对评估的物性、姿态和质心偏移逐例完全相同。

下列命令把新标定和经过验证的原权重绑定。工程目录中也可直接加载已经生成的 `runs/domain-v2/deployment-placement.json`。

```bash
.venv/bin/python -m tacdex.deployment runs/armor-surface-s42/checkpoints/iter_0001500.pt \
  --placement-calibrated --out runs/domain-v2/deployment-placement.json
.venv/bin/python -m tacdex.evaluate_domains runs/domain-v2/deployment-placement.json \
  --kind box --video --out runs/domain-v2/check-box
```

经随机化验证的末段标定可作为直接续训的起点。以下命令固定使用箱子和圆桶的单一训练分布，包含全方位进场、偏心物性和倾斜目标。奖励记录连续双侧承载首次离地、净搬运 0.5 m 及持稳。球体作为独立的地面与取物台压力测试。

```bash
.venv/bin/python -m tacdex.train --multi-object --transport-domain --com-shift .08 \
  --envs 2048 --updates 500 --resume runs/domain-v2/deployment-placement.json \
  --out runs/domain-v3/transport-s42
```

### 按目标倾角检查箱子搬运

在相同的偏心物性和直立起点下，箱子目标按 0°、5°、10°、20°、30° 分组。每组 128 例，倾斜方向在正负滚转和俯仰之间轮换。新标定各组的严格通过数依次为 7、4、5、1、1，原标定为 5、6、4、2、1。两套标定各通过 18 例。测试结果用于检查倾斜目标的可达性和当前的可靠性边界。

```bash
.venv/bin/python -m tacdex.evaluate_domains runs/domain-v2/deployment-placement.json \
  --kind box --count 640 --skip 177920 --com-shift .08 --tilt-degrees 0 5 10 20 30 \
  --video --out runs/domain-v3/angle-new
```

### 倒角周转箱与独立地面摩擦

`--kind beveled_crate` 使用闭合凸网格、均质刚体惯量和按三角面面积均匀采样的点云。周转箱外尺寸为 45 × 35 × 60 cm，垂直四角倒角 32 mm，评估固定模具尺寸并扰动质量、质心和摩擦。接触覆盖按八个侧面和两个端面分别去重计数。

`--ground-friction .68 1.19` 每回合独立抽取地面滑动摩擦系数，用于地面与轮胎、地面与物体的接触。臂甲与物体仍使用独立采样的夹持摩擦。固定地面场景可省略此参数。

地面摩擦和质心偏移同时启用时，两套末段标定使用相同的权重和 960 个配对留出场景。双臂甲严格搬运并保持成功的场景见下表。

| 物体 | 原标定 | 新标定 |
|---|---:|---:|
| 长方体 | 3 / 320 | 8 / 320 |
| 圆桶 | 5 / 320 | 12 / 320 |
| 倒角周转箱 | 1 / 320 | 6 / 320 |

合计有 23 例从失败转为成功、6 例反向变化。底盘事件由 105 例降到 96 例，掉落事件由 563 例增至 585 例。固定地面摩擦的另一组倒角周转箱评估中，新标定严格通过 13/320，原标定通过 8/320。回放例 66 由双侧前臂甲连续承载 0.966 m，腕端未检出受力，底盘未触箱。

用原生 MuJoCo 4.0.1 的限速 PID 重跑同一例，箱体仍由前臂甲承载并在空中完成 0.5 秒持稳，终点误差为 1.23 cm。原生对照包含特意保留的回放例 66，另十二例用来检查其他起始位姿和接触。

```bash
.venv/bin/python -m tacdex.evaluate_domains runs/domain-v2/deployment-placement.json \
  --kind beveled_crate --count 320 --skip 190464 --com-shift .08 \
  --ground-friction .68 1.19 --out runs/domain-v3/check-ground
```

### 末段点云速度阻尼

`--motion-calibrated` 在经验证的抱持姿态上加入末段速度阻尼。以 50 Hz 更新两份点云的位姿误差，用有界低通差分修正臂甲末段对齐，并在接近停车位时降低底盘指令。控制器切换目标时按实例重置差分。部署、续训和定期录像共用同一配置，策略观测仍是点云、本体状态和上一拍动作。

新的封存场景从种子 42 的 Sobol 序列第 262144 行开始。每种形状 2048 例，地面滑动摩擦系数在 0.68–1.19 范围内独立抽取，质心偏移范围为外尺寸的 ±8%。使用同一套 PPO 权重，严格成功数如下。

| 物体 | 基础末段标定 | 加入点云速度阻尼 |
|---|---:|---:|
| 长方体 | 92 / 2048 | 115 / 2048 |
| 圆桶 | 83 / 2048 | 88 / 2048 |
| 倒角周转箱 | 72 / 2048 | 99 / 2048 |

合计 101 例从失败转为成功，46 例反向变化。掉落事件由 3660 例降到 3626 例，底盘事件由 561 例降到 556 例。成功回合的平均受力接触足迹分别为 5.21 和 5.22 cm²。另一组 640 个带偏心的长方体场景两套标定均成功 10 例。箱体目标倾角按 0°、5°、10°、20°、30° 分组时，每组 128 例，加入阻尼后的通过数分别为 5、5、10、1、1。

相同阻尼配合第 2000 轮续训权重，在这 6144 例中通过 326 例，其中长方体 115、圆桶 84、倒角周转箱 127。同期掉落 3757 例、底盘接触 567 例。用于长方体的部署配置继续采用第 1500 轮权重。第 2000 轮检查点和回放保存在阿里云的 `runs/domain-v3/transport-s42`，500 次续训的端到端吞吐为 11701 环境步/秒，未发生求解缓冲区溢出。

```bash
.venv/bin/python -m tacdex.deployment runs/armor-surface-s42/checkpoints/iter_0001500.pt \
  --motion-calibrated --out runs/domain-v3/deployment-motion.json
.venv/bin/python -m tacdex.evaluate_domains runs/domain-v3/deployment-motion.json \
  --kind box --count 2048 --skip 262144 --com-shift .08 \
  --ground-friction .68 1.19 --out runs/domain-v3/check-motion
```

### 可变取物台的球体测试

`evaluate_domains --pedestal --pedestal-clearance .085 .16` 从 18–32 cm 高的刚体取物台起抱。选取的目标球底比台面高 8.5–16 cm。台面和底盘、物体发生实际刚体碰撞，审计把台面产生的外力计到环境支撑。取物台场景中的离地计时从物体底部高于台面 5 cm 时开始。对偏心球体，回合在质心朝下的稳定静置姿态开始。地面起抱基准单独计分。

在固定的 160 个球体留出场景中，经开发场景标定的实验配置完成了 42 次双侧臂甲持续承载、无腕端或底盘事件、向目标移动至少 0.5 m 的搬运，按 2 cm、0.5 秒完整要求通过 0 次。阿里云实验权重和逐例报告在 `runs/domain-v2/sphere-raised-policy-0.pt` 与 `runs/domain-v2/sphere-pedestal-release`。

## 工程和运行

在阿里云进入 `/opt/luoyiji/code/projects/tacdex`。工程使用 Python 3.12、CUDA 13、EGL 和系统 ffmpeg。已有的独立环境为 `.venv`。重建环境时用 `uv venv --python 3.12.16` 和 `uv pip sync requirements.lock`，并确保 PyTorch 与 CUDA 13 的驱动兼容。

```bash
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m tacdex.train --envs 2048 --updates 500 --out runs/example
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m tacdex.train --envs 2048 --updates 500 --out runs/example --resume runs/example/checkpoints/iter_0000500.pt
CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl .venv/bin/python -m tacdex.evaluate runs/example/checkpoints/iter_0001000.pt --out runs/eval-example
```

`--updates` 是本次新增的 PPO 更新数。恢复会读取策略、价值网络、优化器和累计更新数，并重新抽取仿真回合。若输出目录已有比检查点更晚的指标，使用新的输出目录以保留原分支的实验记录。

- 每 500 次更新原子写入 `checkpoints/iter_XXXXXXX.pt`，按迭代号保留最近三份。W&B 的三个槽位记录相同的模型。运行在非 500 的倍数结束时，最新可恢复状态为上一个保存点。
- 每 200 次更新录制固定场景的完整回合。录像在独立进程执行，使用刚更新的确定性 actor，保存到 `videos/iter_XXXXXXX.mp4`，同时记入 W&B。分辨率 640 × 480，25 fps。蓝色为当前点云，红色为目标点云。
- 每个运行保存 `config.json`、`metrics.jsonl` 和结束时的 `result.json`。吞吐包含物理、点云、策略采样及 PPO 更新。录像及写盘时间单列在训练计算之外。
- W&B 项目为 `tacdex`。已登录账号时使用在线模式。离线运行保存在实验目录下的 `wandb/offline-run-*`，登录后可以用 `.venv/bin/python -m wandb sync <离线运行目录>` 同步。

## 控制和观测

每回合在标称长宽高 0.45、0.35、0.60 m 的 ±10% 内独立抽取三边。标称质量为 1 kg，按相同等效密度更新碰撞尺寸、包围盒、质量、转动惯量和求解器参考逆权重。箱子从距底盘 0.98–1.60 m 的地面随机方位起步。目标同时覆盖水平移动、抬升和旋转，其中 20% 是地面目标。

`BoxEnv.get_observations()` 返回 `cloud[B,2,128,6]` 和 `proprio[B,47]`。两份表面云按面面积独立采样，当前云每控制步刷新。每点为底盘偏航系坐标和三维对数最近邻位移，尺度为 0.02 m。本体状态包含臂关节位置和速度、底盘速度与倾姿、上一拍动作。三维力、接近信号和奖励评分点均保留在策略输入之外。

`BoxEnv.set_target(points_world, ids=None)` 接收世界系米单位的箱面点。可传 `[128,3]` 或 `[B,128,3]`，切换目标时重新建立奖励进展和保持计时基线。首版外部目标支持无噪声、同一尺寸、表面覆盖充足的长方体点云。原始目标点直接进入策略；仿真评分用几何拟合恢复的长方体坐标系。多目标执行可创建 `auto_reset=False` 的环境。

动作顺序为左臂六轴、右臂六轴、底盘前向速度、底盘偏航角速度。接口输入归一化至 ±1，按关节范围转换为绝对关节角，底盘上限为 0.35 m/s 和 0.8 rad/s。零臂动作对应双臂张开的待机姿态。每个物理子步执行原模型的目标角限速。

## 成功与验证

奖励云由每回合 32 个随机表面点的四个长方体对称姿态生成。双向最近邻的平均对数误差用于奖励进展，原始双向均距小于 2 cm 即为到达，连续 25 个控制步为保持成功。固定留出评估包含 24 个场景，每类 8 个，报告抬起、跨距离搬运和空中转向的成功、掉箱、侧翻与最大离地高度。评估同时写出逐场景 JSON、可重放轨迹和三任务同屏视频。

```bash
PYTHONPATH=. .venv/bin/python tests/contracts.py
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python tests/environment.py
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python tests/parity.py
```

`tests/reference.py` 用原生 MuJoCo 4.0.1 生成已入库的独立参考轨迹。对照覆盖自由挥臂、底盘圆弧和脚本双臂夹持抬升。脚本位姿仅用于验证物理，并未作为 PPO 演示输入。

## 搬运训练与严格验收

默认 PPO 的训练奖励包含双腕接近箱体相对两侧、实际离地以及点云误差的进展。保持时间仍按 50 Hz 计数。在新的训练进程中，首次保持成功后继续采样到超时或侧翻，让策略仍能获得持稳奖励；固定评估在首次保持成功时结束回合。

可运行三种对照，均使用种子 42 和一套固定的随机起点、箱尺寸与目标分布。

- 直接运行 `tacdex.train`，从头训练点云 PPO，或通过 `--resume` 续训。
- `tacdex.warmstart --memory --out runs/student` 在真实碰撞仿真中收集双腕示范，将控制指令拟合到学生网络。`tacdex.train --anchor --resume runs/student/initial.pt --envs 2048 --updates 1500 --out runs/student-ppo` 固定学生网络作先验，由 PPO 学习有界修正。部署只使用点云、机器人本体感知和从观测保存的记忆。示教器仅在采集标签时读取模拟器状态。
- `tacdex.train --feedback --envs 2048 --updates 500 --out runs/feedback-ppo` 使用几何闭环控制与残差 PPO。每一拍先从两份无序点云拟合箱面，用实测关节角和静态连杆几何重建腕部姿态，再由 PPO 修正参考动作。评估时可加 `--reference-only` 单独测量几何控制器，区分反馈先验与学习的贡献。

上述模块用 `.venv/bin/python -m` 启动。评估输出的 `held` 要求 2 cm 原始双向均距连续保持 0.5 秒。长距离任务的 `carried_to_goal` 还要求箱底连续高于地面 5 cm 的同一段运动中，沿目的地方向净前进至少 0.5 m，并在悬空中保持目标。每例同时保存终点误差、连续悬空位移、对齐期间的双臂接触步数。录像中绿色半透明箱子表示目标，箱底高度由真实物理姿态计算。

默认评估的三个任务各 8 例。`--split unseen` 使用独立固定的 96 个连续随机化姿态，含 32 个 0.70–1.10 m 的长距离搬运目标。用于报告的示例录像选取按案例编号排序后第一个满足全程无底盘接触和严格搬运条件的轨迹。

## 双腕任务空间策略

学生网络从当前箱面云、目标云及接近阶段的几何记忆，预测双腕中心、半腕距、相对旋转和底盘指令。机器人雅可比把预测腕姿转换为 12 个绝对关节角。阶段记忆使用已观测到的箱面位置、底盘航向和夹持后的时间。示教器在训练时提供腕部动作标签，部署时执行学生网络及 PPO 学到的关节和底盘修正。

在工程根目录执行以下命令可复现单种子流程。蒸馏使用 512 个世界收集示教。PPO 的 1024 和 2048 档均能完成 rollout 及更新，5 次更新的对照选用了 2048 档。

```bash
.venv/bin/python -m tacdex.distill --out runs/cartesian-student-s42
.venv/bin/python -m tacdex.train --envs 2048 --updates 500 --alignment-reward \
  --resume runs/cartesian-student-s42/initial.pt --out runs/cartesian-align-s42
.venv/bin/python -m tacdex.evaluate runs/cartesian-align-s42/checkpoints/iter_0000500.pt \
  --split verification --out runs/cartesian-align-s42/evaluation-verification
.venv/bin/python tests/audit_carry.py runs/cartesian-align-s42/evaluation-verification
```

`--alignment-reward` 使用评分点云对数误差的逐步改善。箱心首次平移超过 2 cm 或箱体旋转超过 5° 后，关闭小权重的接近辅助项。到位和持稳仍按 2 cm、25 拍判断。`--split verification` 使用同一固定 Sobol 序列的后续 96 个场景。评估从外部世界系点云设置目标，在 `replay.npz` 中保存 50 Hz 箱体姿态、评分点及左右臂接触。独立复核程序使用 CPU 最近邻树逐例重算搬运结果。

在策略循环中，每拍提供 128 个当前箱面点和 47 维本体状态。目标点只在换目标时更新。以下示例中张量的首维是机器人实例数。

```python
from tacdex.inference import BoxController

controller = BoxController(checkpoint_path, worlds=1, device="cuda:0")
controller.set_target(target_points_world)
action = controller.act(current_points_world, base_xyz_world, base_yaw_rad, proprio)
arm_angles_rad, forward_m_s, yaw_rad_s = controller.physical_targets(action)
```

原生引擎的闭环对照在 MuJoCo 4.0.1 和带 PyTorch、rsl_rl 的独立环境中执行。它从地面重新运行 8 个固定搬运场景，使用原生 PID、独立随机点云和每拍重新计算的策略动作。先用 `--split fixed` 生成固定回放，再执行 `PYTHONPATH=. python tests/native_policy.py CHECKPOINT FIXED_REPLAY.npz --device cuda:0 --out native-fixed.json`。

### 单箱搬运实测

种子 42 的正式策略以点云和本体状态为输入，使用任务空间示教初始化，再用对齐进展奖励完成 500 次 PPO 更新。单张 RTX 5090、2048 个世界累计执行 24,576,000 个控制步，平均每秒 20,085 个环境步。第 200、400 次更新各有一段 20 秒的训练录像。

| 评估 | 严格搬运成功 |
| --- | ---: |
| GPU 固定场景 | 6 / 8 |
| GPU 第一组连续随机化留出场景 | 13 / 32 |
| GPU 封存验证场景 | 10 / 32 |
| 原生 MuJoCo 4.0.1 固定场景 | 5 / 8 |

封存验证组的 10 次成功沿目标方向悬空净移动 0.72–1.07 m，终点点云误差为 1.41–1.88 cm。逐拍复算确认这 10 次的最后 0.5 秒里，两臂每拍都接触箱体。该组 32 次搬运中有 13 次检测到掉箱，侧翻为 0 次。封存组的纯抬升目标有 2/32 达到几何持稳，较大角度的空中旋转为 0/32。

在同一组封存搬运目标上，直接进行 2000 次点云 PPO 更新的对照成功 0/32，仅用任务空间示教初始化的学生成功 11/32。此次模拟验证了带示教的策略能完成单目标抱箱搬运，PPO 微调没有提高这组场景的成功数。另做的一次在线换目标测试中，8 例有 6 例到达第一目标；第一目标到位后将同一箱子的目标横移 0.60 m 并转动 0.35 rad，6 例均在第二目标持稳前落地。

阿里云训练产物位于工程内的 `runs/cartesian-align-s42`。权重为 `checkpoints/iter_0000500.pt`，三组逐例评估、回放和独立复核分别在 `evaluation-fixed`、`evaluation-unseen` 和 `evaluation-verification` 下。W&B 运行数据保存在该实验目录的 `wandb` 子目录。

## 箱体避碰和大面积抓取

从已完成 500 次更新的双腕策略续训，使用开发场景选择的停靠与夹持参数。部署接口仍使用当前及目标点云和本体状态。进场方向、腕深和前臂滚转按箱面几何确定。运输时，控制器给箱底预留高度，在靠近目的地前调整底盘航向。夹持和驱动命令仍叠加 PPO 学到的关节、车速残差。末段放置标定为转动和降箱预留水平净空，并逐渐减小转速。底盘、驱动轮及脚轮与箱体保持物理碰撞。

```bash
.venv/bin/python -m tacdex.train --envs 2048 --updates 500 --grasp-reward \
  --resume runs/cartesian-align-s42/checkpoints/iter_0000500.pt --out runs/contact-transport-s42
.venv/bin/python -m tacdex.deployment runs/contact-transport-s42/checkpoints/iter_0001000.pt \
  --out runs/contact-transport-s42/deployment.json
.venv/bin/python -m tacdex.evaluate runs/contact-transport-s42/deployment.json \
  --split verification --out runs/contact-transport-s42/evaluation-verification
.venv/bin/python tests/audit_carry.py runs/contact-transport-s42/evaluation-verification
```

`BoxController("runs/contact-transport-s42/deployment.json")` 会校验并加载对应的检查点，再应用冻结的四项末段标定。也可以直接传入检查点来复现训练时的十项控制参数。`tacdex.fit_grasp CHECKPOINT --out pose.json` 在开发场景搜索六项夹持参数。以 `--pose pose.json` 搜索四项运输参数，再以十项参数的结果作为 `--pose` 搜索末段放置参数。运行方式均为 `.venv/bin/python -m`。三个搜索阶段和最终留出场景使用不同的起始位置及目标。

每个 2 ms 物理步检查箱体与底盘、车轮的接触。训练回合在首次接触时扣分并结束。评估持续到几何保持、侧翻或 20 秒时限，`clear_carry` 要求完成严格悬空搬运且全程无底盘接触。

双臂同时对箱子施加法向力时，分别把接触位置投到六个箱面，统计被占用网格的并集。网格标称边长约 16 mm，每个箱子的单格面积按实际尺寸计算。每个控制步重新计数，落在同一格的多个接触点只贡献一次面积。面积奖励随对齐程度和目标离地要求加权。`air_area_cm2` 是箱底离地超过 5 cm 时的平均双臂受力覆盖面积，单侧接触或松手的帧计零，整回合未抬起也计零。`grasp_area_cm2` 只对悬空且有双侧受力的帧平均。这些指标度量刚体求解器的受力接触足迹，真实硅胶接触面积需要实物标定。

回放的 `chassis_hit_50hz` 保存每个控制周期十个物理子步的底盘事件并集，`bilateral_area_cm2_50hz` 保存该控制步末的受力覆盖面积。接触力和接近测距均未作为策略输入。

### 避碰与受力覆盖的配对实测

在相同起点、目标点云、箱体尺寸分布及时间限制下重跑旧策略和部署策略。表内碰撞数和成功数均以长距离搬运回合计，覆盖为每个回合悬空期间的平均双臂受力占格面积，再对回合平均。

| 搬运场景 | 回合数 | 旧策略碰底盘 | 新策略碰底盘 | 旧策略无碰撞成功 | 新策略无碰撞成功 | 旧覆盖（cm²） | 新覆盖（cm²） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU 固定 | 8 | 8 | 1 | 0 | 2 | 6.43 | 8.11 |
| GPU 留出 A | 32 | 29 | 2 | 3 | 9 | 6.83 | 7.89 |
| GPU 留出 B | 32 | 28 | 1 | 3 | 10 | 7.13 | 7.78 |
| 原生 MuJoCo 4.0.1 固定 | 8 | 8 | 0 | 0 | 2 | 6.91 | 8.33 |

GPU 的 72 个搬运回合中，新策略记录到 4 次回合级底盘接触，21 次全程无碰撞的严格搬运成功，14 次掉箱和 1 次侧翻。GPU 与原生引擎的固定场景具有相同起点，统计分别报告。三组 GPU 回放均经 50 Hz 离线复算。

正式训练使用单张 RTX 5090、2048 个世界和种子 42。从第 500 次检查点继续 500 次更新，平均 15,832 环境步/秒。十项夹持及运输参数参与续训，四项末段参数在单独的开发场景标定后与原权重绑定。阿里云目录 `runs/contact-transport-s42` 中，`deployment.json` 是部署入口，`deployed-verification` 保存验证回放，`paired-report.json` 汇总各组结果。W&B 为离线记录。

额外的滑箱退让对照使用两组独立开发集，各有 128 个搬运回合。第一组加入退让后底盘接触从 9 例降到 6 例，无碰撞成功均为 46 例。第二组接触从 3 例升到 5 例，无碰撞成功从 41 例降到 39 例。部署配置采用验证表现较稳定的末段净空与转速控制。
