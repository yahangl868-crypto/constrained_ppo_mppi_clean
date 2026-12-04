# 约束 PPO-MPPI · 第三轮定稿复现

本工程复现六种控制方法在五个场景中的闭环表现。主方法是**安全优先切换式约束 PPO-MPPI**。每个控制周期只对一批候选动作执行前向仿真，内循环复用候选的任务、安全和紧迫风险账，按估计风险选择任务或安全更新。完整评测覆盖高压场景、低样本预算与白噪声复核。

## 方法与代码入口

| 方法 | 每周期候选与更新 | 实现位置 |
| --- | --- | --- |
| 普通 MPPI | 一轮 N 条候选，按任务与软惩罚的联合权重更新均值 | `controllers.plan_baseline`、`numba_backend.mppi_mean` |
| 三轮退火 MPPI | 三轮分别采样 N 条，协方差倍率依次为 1、0.5、0.25 | `controllers.plan_baseline`、`configs/default_v3_frozen.json` |
| 原静态加权单轮约束 PPO-MPPI | 一轮 N 条，共用静态代价权重并执行 3 次剪切更新 | `costs_and_ledgers.baseline_batch`、`numba_backend.static_ppo` |
| MPPI + 单步 CBF | 一轮 N 条，使用离散屏障约束筛选首动作 | `controllers.run_episode`、`numba_backend.filter_action` |
| 内循环原始-对偶增广拉格朗日约束 PPO-MPPI | 一轮 N 条，复用三账做 15 次增广拉格朗日更新 | `controllers.plan_dynamic`、`costs_and_ledgers.optimize_batch` |
| 安全优先切换式约束 PPO-MPPI | 一轮 N 条，复用三账做 3 次任务或安全更新，再选出本周期动作序列 | `controllers.plan_dynamic`、`costs_and_ledgers.optimize_batch` |

### 单个 MPC 周期

1. `controllers.run_episode` 读入当前状态 `[x, y, θ, v]` 与上周期移位后的 30 步动作均值。`scenarios.obstacle_centers` 按当前时刻和障碍速度构造未来 31 帧的位置。
2. `controllers.draws` 从 `[种子, 控制周期, 采样轮次]` 派生转向和加速随机流。`numba_backend.sample_actions` 对转向扰动施加一阶时间相关，在限幅后输出候选。`numba_backend.rollouts` 批量积分候选状态。
3. `numba_backend.aabb` 精确筛选相关圆障碍。经典软惩罚使用端点缓冲和撞圆计数。动态约束使用同一候选的扫掠碰撞信息、位置净空及三账代价。
4. 两种动态约束方法对同一固定候选批次执行内循环。`numba_backend.apply_offset` 将白化空间偏移还原为有时间相关性的控制序列。`MPPI + 单步 CBF` 在执行前用屏障筛选首动作。
5. 执行选中序列的首动作。`dynamics.advance` 先更新并限幅速度、再更新航向与位置。`dynamics.relative_clearance` 在车体与移动圆的相对线段上判定物理碰撞，`first_contact` 计算首次接触比例。反馈真实状态，左移控制序列并在尾部补零。

### 三账、风险估计与分支

| 分量 | 数学含义 | 实现位置 |
| --- | --- | --- |
| 任务优势 $A_i^{\mathrm{task}}$ | 对累计目标距离、终点距离、控制能量和变化代价做温度加权，使用 `N × 归一化权重 − 1` | `objective_cost`、`advantage` |
| 安全优势 $A_i^{\mathrm{safe}}$ | 使用时间衰减缓冲侵入、最差侵入、最大穿透及首碰时序构成安全代价，再独立计算优势 | `risk_costs`、`advantage` |
| 紧迫风险 $c_i^{\mathrm{risk}}$ | 对每步的临界净空不足和碰撞指示加权，权重为归一化的 $\gamma^h$ | `risk_costs`、`controllers.time_weights` |

白化候选噪声 $\epsilon_i$ 与当前偏移 $z$ 的对数似然比为 $\ell_i = \epsilon_i^\mathsf{T} z - \|z\|^2/2$。`likelihood` 以 $w_i = \exp(\ell_i-\max_j\ell_j)$ 计算自归一化重要性采样风险 $\widehat C=\sum_i w_i c_i^{\mathrm{risk}}/\sum_i w_i$。PPO 的剪切代理目标和风险估计分别计算，内循环更新过程中沿用初始仿真的三账。

- **安全优先切换式约束 PPO-MPPI**使用 $K=3$、$\delta=0.035$。风险高于红线时更新安全优势，在可行区更新任务优势。最终优先选择可行迭代点中的最大任务代理值。全部迭代点均不可行时选风险最小点。
- **内循环原始-对偶增广拉格朗日约束 PPO-MPPI**使用 $K=15$、$\delta=0.014$。安全梯度的系数为 $\lambda + \rho\max(0,\widehat C-\delta)$，每次更新后再以新风险更新并投影乘子。距离门控用当前净空调节对偶步长。

`optimize_batch` 的更新只依据任务与安全代理目标。动作执行沿用共同物理限幅和各方法的冻结规则。

## 工程结构和数据流

```text
constrained_ppo_mppi_clean/
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── src/constrained_ppo_mppi/
│   ├── __init__.py
│   ├── dynamics.py            单步积分、动作限幅和接触几何
│   ├── scenarios.py           场景数据、冻结地图读取及确定性生成
│   ├── costs_and_ledgers.py    经典软惩罚、三账、SNIS、PPO 内循环
│   ├── numba_backend.py       批量积分、筛选、动作更新及单步 CBF
│   └── controllers.py         六种方法与闭环协议
├── benchmarks/
│   ├── run_v3_benchmark.py    正式评测与串行计时
│   └── plot_v3_figures.py      汇总、采样云和闭环轨迹的独立重绘
├── configs/
│   ├── default_v3_frozen.json  冻结方法参数、场景版本和地图校验值
│   └── maps.json              五个场景 × 50 个种子的冻结地图
└── docs/research_summary.md
```

`run_v3_benchmark.py` 读取配置和地图，经 `controllers` 调用几何、代价与 Numba 后端，再把每局轨迹、逐局表和分组表写入输出目录。`plot_v3_figures.py` 可直接读取这套输出重绘。在采样云图中，它从保存的闭环状态与同种子候选重建两种动态约束方法的内循环，不改写评测数据。

| 场景 | 冻结定义与生成方式 |
| --- | --- |
| 六圆参考图 | 固定起终点与六个静态圆，所有正式种子共享几何 |
| 高密直线阻挡随机圆林 | 方案 2，种子决定圆分布，`forest` 用栅格连通性认证通行间隙 |
| 双级交错非凸阻挡陷阱 | 方案 0，`pockets` 构造交错的非凸入口与死胡同 |
| 窄廊连续穿桩障碍道 | 方案 0，`chicane` 沿曲线布置圆墙与连续穿桩 |
| 高速多向封锁动态交叉场 | 方案 2，`crossing` 将固定圆与多个匀速移动圆组合 |

正式运行加载 `configs/maps.json` 并校验 SHA-256，起点、终点、半径、速度和场景参数均来自冻结记录。`scenarios.build(scene, seed, variant)` 提供同定义的确定性地图生成入口。

## Windows 与 Ubuntu 运行手册

使用 **Python 3.11**。在仓库根目录创建并启用虚拟环境。

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

也可直接用 `.\.venv\Scripts\python.exe` 执行后续命令。绘图会自动查找 Microsoft YaHei、SimHei 或已安装的 Noto Sans CJK。

**Ubuntu**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sudo apt install fonts-noto-cjk
```

绘图使用 Agg，在无桌面环境也可运行。可用 `--font` 指定自己的中文字体文件。要从其他 Python 脚本导入 `constrained_ppo_mppi`，可在仓库根目录执行 `python -m pip install -e .`。

### 快速试跑与独立绘图

```bash
python benchmarks/run_v3_benchmark.py --budget 768 --scene "六圆参考图" --seeds 0 --correlation 0.35 --workers 1 --skip-serial --output results/smoke
python benchmarks/plot_v3_figures.py --input results/smoke
```

这条命令对同一种子运行六种方法。`--seeds 0:4` 表示含两端的种子范围。可重复传入 `--budget` 或 `--scene`。快速与正式输出使用独立目录，便于同时保留两个矩阵。

### 第三轮完整复现

```bash
python benchmarks/run_v3_benchmark.py
python benchmarks/plot_v3_figures.py
```

| 转向噪声相关系数 | 每轮预算 | 场景 |
| --- | --- | --- |
| 0.35 | 768 | 五个场景 |
| 0.35 | 128、256、512 | 四个高压场景 |
| 0 | 256、768 | 四个高压场景 |

每个正式条件使用种子 0–49，共 7,500 局。默认以 6 个进程批跑，BLAS 固定单线程。串行阶段使用每组的前五个种子，共 750 局，预热后重新实测。预测时域固定 30 步，步长 0.1 s，规划与实际执行均使用标称动力学。冻结配置包括两种动态约束方法的温度、风险红线、步长和剪切参数，以及基线软惩罚权重、屏障系数和搜索网格。三轮退火 MPPI 的每周期前向仿真总数为 `3 × N`。

- `formal/<相关系数×100>/<预算>/episodes.csv` 记录每局结局、时间、最小净空、步数和原始轨迹路径。
- `formal/…/summary.csv` 记录成功、碰撞和超时数、到达时间、每局最小净空中位数及单步耗时。`serial/` 同结构保存独立计时。
- `raw/*.npz` 保存闭环逐帧状态、动作与风险诊断。冻结配置及源码签名相同的正式局可以复用。计时区间从障碍预测起至动作选定与移位完成。
- `verification.json` 记录实际矩阵、种子、局数、校验值和轨迹字段。`figures/` 生成定稿的 11 组 PNG（300 DPI）与 PDF。快速子集绘制具备数据条件的图。

## 迁移核对与导出范围

静态依赖从纯净控制器、第三轮评测和绘图入口向下追踪。核心保留冻结运动学、实际使用的场景配置、障碍筛选、三账和六种更新。实验端保留冻结矩阵和采样云重绘所需的同批回放。固定参数和公式可在配置及对应源文件直接核对。

导出范围剔除了历史在线辨识、过渡实验、校准试调入口、废弃控制器、旧测试、调试脚本、旧任务提示、虚拟环境、二进制依赖及历史评测产物。完整定稿结果摘要见 [研究速查](docs/research_summary.md)。
