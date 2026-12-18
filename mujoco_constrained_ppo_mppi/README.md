# MuJoCo 约束 PPO-MPPI · Franka Panda 全身避障

本子工程在 Ubuntu 上统一使用 JAX CUDA、MuJoCo 和 MJX。Franka Panda 使用 7 轴位置指令完成全身避障，Skydio X2 使用官方四旋翼模型运行并发悬停测速。两个机器人分别实现 `BaseTask`，控制器只接收任务状态、动作限幅、批量预测和代价。

## Ubuntu 复现

在 PPO-MPPI 仓库根目录运行。安装脚本根据 `nvidia-smi` 报告的 CUDA 主版本选择 GPU 轮子，CUDA 13 初始化失败时尝试 CUDA 12。GPU 验收要求 `jax.devices()` 返回 `CudaDevice`。激活脚本探测 EGL 和 OSMesa，关闭 XLA 显存预分配，并将 OpenBLAS 固定为单线程。

```bash
bash mujoco_constrained_ppo_mppi/scripts/install_ubuntu_env.sh
source mujoco_constrained_ppo_mppi/env_setup.sh
python -c 'import jax; print(jax.__version__, jax.devices())'
python -m mujoco_constrained_ppo_mppi.scripts.verify_env_and_speed
python -m mujoco_constrained_ppo_mppi.scripts.smoke_test_franka
python -m mujoco_constrained_ppo_mppi.scripts.run_pilot_benchmark
python -m mujoco_constrained_ppo_mppi.scripts.render_overlays
```

原有 2D 冒烟按根目录 README 的六圆参考图命令执行。Ubuntu 的 Noto TTC 在 Matplotlib 中可能只登记第一张字面，2D 绘图增加了这个字体族名作为末位回退。本工程绘图优先从 Fontconfig 读取 Noto Sans CJK SC 的 TTC 字面，也支持已安装的文泉驿微米黑和黑体。

## 模型、接口与净空

- `assets/` 保存两套稀疏检出的 MuJoCo Menagerie 官方模型及许可证，`MENAGERIE_REVISION` 记录修订。官方目录包含原始模型、可视网格和纹理。 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- `envs/base_task.py` 定义 `reset()`、`step_true()`、`rollout_batch()`、`evaluate_rollouts()` 和共享动作先验。Franka 的执行采用官方惯量、7 组限力位置伺服器和固定张开的夹爪。Skydio 的四通道推力、飞行状态和悬停目标在环境层定义，后续可以在该层扩充三维净空与穿障代价。 [Hydrax](https://github.com/vincekurtz/hydrax) · [DIAL-MPC](https://github.com/LeCAR-Lab/dial-mpc)
- `geometry/capsule_sdf.py` 使用官方碰撞网格拟合 13 个胶囊，覆盖底座、各连杆、手掌和夹爪。全身净空取胶囊与障碍、桌面和指定非相邻自碰对中的最小值。盒外分段求解析投影，盒内取 Minkowski 和的最近面。有限圆柱外投影和内侧支撑平面通过标量二分求至浮点精度。球、桌面和胶囊对直接用解析式。所有净空为米，负值是此几何模型内的平移穿透深度。
- 两种 Franka 预测后端都调用同一 JAX 净空，每 20 毫秒检查一次。整机 MJX 预测推进官方刚体动力学，伺服预测通过原生 MuJoCo 在空场标定短步长的饱和执行器响应。闭环物理接触在原生 MuJoCo 中求解，每 4 毫秒检查一次接触和有符号净空。测速使用同批候选，分别报告首轮和 GPU 同步后的热运行时间，以及相对原生闭环的关节角预测误差。 [JAX 安装指南](https://docs.jax.dev/en/latest/installation.html)

## 冻结的先导评测协议

| 方法 | 每个控制步的 144 条候选如何使用 |
| --- | --- |
| 普通 MPPI | 一轮 144 条，按任务代价与标准软约束更新 |
| 三轮退火 MPPI | 每轮 48 条，协方差倍率依次为 1、0.5、0.25 |
| 原静态加权单轮约束 PPO-MPPI | 一轮 144 条，以静态软约束和任务代价构造优势，执行三次剪切更新 |
| 内循环原始-对偶增广拉格朗日约束 PPO-MPPI | 一轮 144 条，复用三账做 15 次原始-对偶更新 |
| 安全优先切换式约束 PPO-MPPI | 一轮 144 条，复用三账做三次优先级切换更新。可行区按任务代理目标选择，失去可行区时按 SNIS 紧迫风险选择 |

五种方法共享立方 B 样条、动作限幅、任务代价、基于目标距离的采样收缩、真实执行与碰撞口径。三种经典方法共享相同缓冲余量、缓冲平方罚权和显式碰撞罚权。两种动态约束方法以任务优势、安全优势和时间衰减后的紧迫风险为三账。内循环通过白化噪声下新旧采样分布的比值计算 SNIS 风险，复用同一批已预测轨迹。

所有场景的控制参数都来自 `configs/franka_avoidance.yaml`。三个场景分别为肘腕分层箱柱通道、交错高柱与悬箱夹缝、悬梁压顶与侧向绕柱，包含静态箱、柱、球以及桌面。场景参考路点用于几何自检和真实执行复核。由种子 0 校准公共采样参数后，用种子 11、12 和 13 评测每个场景的五种方法，共 45 局。每局最长 7.5 秒，末端误差、姿态误差与关节速度同时达标连续三步判为成功。

## 输出索引

| 路径 | 内容 |
| --- | --- |
| `results/environment/hardware.json` | Ubuntu、CPU、内存、磁盘、GPU、CUDA、依赖、字体与渲染后端 |
| `results/environment/requirements.lock.txt` | 本次 Ubuntu 虚拟环境的完整 Python 依赖版本 |
| `results/environment/speed.csv` | Franka 两个预测后端与 Skydio X2 的各并发规模测速 |
| `results/environment/rollout_accuracy.json` | 两个 Franka 预测后端相对原生物理执行的关节角误差 |
| `results/smoke/verification.json` | 解析几何样例、三个场景的直达与参考绕行净空、物理绕行和单局校准 |
| `results/pilot/先导评测报告.md` | 完整 15 组的成功、碰撞、超时、净空和规划耗时 |
| `results/pilot/episodes.csv`、`summary.csv`、`manifest.json` | 逐局统计、按场景与方法汇总、冻结配置哈希及预算 |
| `results/pilot/figures/` | 三套全身轨迹残影与诊断曲线、一张结局对比图、三段对比 MP4 |
