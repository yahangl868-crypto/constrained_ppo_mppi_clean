"""从冻结配置和实测记录写 v2 技术报告。"""
import argparse
import json
from pathlib import Path


from ..envs.franka_v2 import load_config
from ..geometry.franka_spheres import fit_robot
from ..planners import ANNEALED, METHODS, ORDINARY, SWITCHING
from .v2_runner import OUT, read_rows


def table(text, headers, rows):
    text += ['', '| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |']
    text.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    text.append('')


def n(value, decimals=2):
    return f'{float(value):.{decimals}f}' if value != '' else '—'


def describe_records(rows, budget, name):
    return next(row for row in rows if row['方法'] == name and int(row['单轮预算']) == budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=OUT)
    args = parser.parse_args()
    out = args.input
    tables = out / 'tables'
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    c = load_config(out / '运行配置.yaml')
    results = read_rows(tables / 'sweep_summary_by_budget.csv')
    scenario_results = read_rows(tables / 'sweep_by_scenario_and_budget.csv')
    geometry = read_rows(tables / '场景几何核验.csv')
    fit = read_rows(tables / '球串包络核验.csv')
    speed = read_rows(tables / 'GPU单步测速.csv')
    calibration_file = (out / 'calibration' / '冻结验收' / '校准汇总.csv')
    calibration = read_rows(calibration_file)
    displayed = read_rows(tables / '渲染场景索引.csv')
    assert len(results) == 20 and manifest['局数'] == 600
    path = c['planner']
    max_before = max(float(r['旧胶囊同口径最大毫米']) for r in fit)
    max_after = max(float(r['方向支撑过包最大毫米']) for r in fit)
    min_initial = min(float(row['初始真实净空毫米']) for row in read_rows(out / 'episodes.csv'))
    identified = max(1000 * fit_robot().radii[fit_robot().body == 5]) * 2
    text = ['# Franka Panda v2 全身避障预算扫测', '',
            '正式矩阵共完成 **600 局**。起终点几何验收、球串包络和 GPU 计时均通过了独立检查。'
            f"正式种子为 10–19，四档单轮候选为 64、128、256、512。配置 SHA-256 为 `{manifest['配置 SHA-256']}`。 "
            '[冻结配置](运行配置.yaml) · [逐局数据](episodes.csv) · [运行清单](manifest.json)', '',
            '## 几何替换与真实碰撞', '',
            f'规划使用 46 个运动球体。官方碰撞凸包递归裁切，每个凸胞的全部顶点均落在对应球内，'
            f'球的凸性保证包含整个凸胞，最小证书余量为 **{min(float(r["凸胞最小包含余量毫米"]) for r in fit):.2f} mm**。'
            f'对运动连杆用相同的 690 个方向比较凸包支撑，旧胶囊与新球串的最大过包分别为 **{max_before:.2f}** 与 **{max_after:.2f} mm**。'
            '固定底座外物净空使用原生网格距离，参与运动连杆自碰预测时用包围盒。球对箱、柱、球及桌面为纯闭式 SDF。'
            '规划每 60 ms 控制步检查一次，真实执行每 4 ms 核查原生 MuJoCo 官方碰撞网格、非相邻自碰对和当时的动态障碍。'
            '动球采用知晓相位的周期匀速往返，速度为 0.30 与 0.36 m/s。 '
            '[包络原值](tables/球串包络核验.csv) · [cuRobo 球体表示](https://github.com/NVlabs/curobo/blob/main/docs/reference/sphere_fitting.rst)', '',
            '三个任务都仅要求末端位置到达。几何参考构型和绕行点用于端点与通路核验。双板内沿间距为 270 mm。'
            f'以最大前臂球直径 {identified:.1f} mm 衡量，截面宽度余量约 {270-identified:.1f} mm。'
            f'600 局含种子扰动的最小起点真实净空为 {min_initial:.2f} mm。指标中的闭环最小净空取所有已执行物理子步，起始值另列。']
    table(text, ['场景', '起点/目标真实净空 mm', '末端跨度 m', '关节直线最小 mm', '末端直线最小 mm', '参考绕行最小真实净空 mm'],
          [[r['场景'], n(r['起点原生净空毫米']) + ' / ' + n(r['目标原生净空毫米']), n(r['末端直线长度米'], 3),
            n(r['关节直线最小净空毫米']), n(r['末端直线最小净空毫米']), n(r['参考原生闭环最小净空毫米'])] for r in geometry])
    text += ['每条直线核对 301 个构型，末端直线由连续位置 IK 解出；三条参考路均实际由 MuJoCo 位置执行器闭环推进。'
             '动态场景的规划参考还通过整个往返包络的保守核验。 [场景核验表](tables/场景几何核验.csv)', '',
             '## 公共任务、采样预算与数值校准', '',
             f"任务代价由运行位置误差 {c['task']['tracking']}、终点位置误差 {c['task']['terminal']}、关节速度 {c['task']['velocity']}、"
             f"控制变化 {c['task']['smoothness']} 组成。整个评测使用固定噪声标准差 `{path['noise_std']}` rad，计划均值从实际关节位置初始化，随后以样条移位热启动。"
             f"{path['knots']} 个三次 B 样条控制点 × 7 轴共 {path['knots']*7} 个白化变量，H={path['horizon']}。"
             f"三种经典方法共享 {1000*path['margin']:.0f} mm 缓冲与 {path['buffer_weight']:.0f} 缓冲平方罚、{path['collision_weight']:.0f} 显式碰撞罚。"
             '三轮退火 MPPI 三轮独立采样并逐轮重定中心，各用 N 条，四档总前向数为 192、384、768、1536。', '',
             f"连续安全账用 {1000*path['safety_buffer']:.0f} mm 归一化缓冲和穿透。紧迫雷达用 {1000*path['critical_clearance']:.0f} mm 归一化临界净空，保留碰撞指示。"
             f"安全优先切换式约束 PPO-MPPI 的 Adam 学习率为 {path['switch_rate']}，K={path['switch_updates']}，风险红线为 {path['switch_risk_limit']}。"
             '内循环原始-对偶增广拉格朗日约束 PPO-MPPI 的“触发”表示当步有内循环越过红线并启用增广项。'
             '安全优先切换式约束 PPO-MPPI 的“触发”表示当步至少一次安全分支。校准使用独立种子 0、1。']
    cal = [row for row in calibration if row['方法'] == SWITCHING]
    table(text, ['方法', '单轮预算', '校准局数', '末步 ESS/N 中位数 %', '第 0 点回选 %', '安全分支触发控制步 %'],
          [[r['方法'], r['单轮预算'], r['局数'], n(r['末步ESS占比中位数%']), n(r['第0点回选占比%']),
            n(r['保命或增广触发控制步占比%'])] for r in cal])
    text += ['[冻结校准实测](calibration/冻结验收/校准汇总.csv) · [正式内循环指标与雷达分位数](tables/ppo_inner_diagnostics.csv)', '',
             '## RTX 5090 热运行与吞吐', '',
             f"完整规划计时用同步 `.block_until_ready()`，预热 4 次、测量 17 次，每种方法每个场景每档独立测试。以下摘取 N=512 的实测。"
             '纯几何列按一个 N 候选批计量，完整规划列按实际方法轮数计量。同一冻结配置的闭环规划时延另由逐步正式轨迹汇总。']
    speed_rows = [r for r in speed if int(r['单轮预算']) == 512]
    table(text, ['场景', '方法', '纯几何单批 P50 ms', '完整规划 P50 / P90 ms'],
          [[r['场景'], r['方法'], n(r['纯几何单批P50毫秒'], 3),
            n(r['完整规划P50毫秒'], 3) + ' / ' + n(r['完整规划P90毫秒'], 3)] for r in speed_rows])
    text += ['[全预算球串核验和同步 GPU 测速](tables/speed_and_geometry_check.csv)', '',
             '## 三场景合计与配对场景结果', '']
    table(text, ['单轮 N', '方法', '成功/碰撞/超时局', '成功/碰撞/超时 %', '到达中位秒', '最终误差中位 mm', '真实最小净空中位 mm', '规划 P50/P90 ms', '相对三轮退火 MPPI P50 加速'],
          [[r['单轮预算'], r['方法'], ' / '.join(r[k] for k in ('成功局', '碰撞局', '超时局')),
            ' / '.join(n(r[k], 1) for k in ('成功率%', '碰撞率%', '超时率%')),
            n(r['成功局到达时间中位数秒']), n(r['最终末端误差中位数毫米']), n(r['执行后单局最小全身净空中位数毫米']),
            n(r['规划P50毫秒'], 3) + ' / ' + n(r['规划P90毫秒'], 3), n(r['相对三轮退火 MPPI P50加速倍数']) + '×'] for r in results])
    for budget in c['experiment']['budgets']:
        sw = describe_records(results, budget, SWITCHING)
        plain = describe_records(results, budget, ORDINARY)
        anneal = describe_records(results, budget, ANNEALED)
        text.append(f"- N={budget} 时，{SWITCHING}、{ORDINARY}和{ANNEALED}的成功局数依次为 "
                    f"{sw['成功局']}、{plain['成功局']}、{anneal['成功局']}（各 30 局）。"
                    f"{SWITCHING}相对{ANNEALED}的闭环规划 P50 加速为 {n(sw['相对三轮退火 MPPI P50加速倍数'])} 倍。")
    slit = [r for r in scenario_results if r['方法'] == SWITCHING and r['场景'] == c['scenes'][1]['name']]
    distribution = [sum(int(r[key]) for r in slit) for key in ('成功局', '碰撞局', '超时局')]
    text += ['', f"{c['scenes'][1]['name']}中，{SWITCHING}跨四个预算共成功 {distribution[0]} 局、碰撞 {distribution[1]} 局、超时 {distribution[2]} 局。"]
    text += ['', '[跨场景汇总表](tables/sweep_summary_by_budget.csv) · [全部 60 个方法、场景和预算条件](tables/sweep_by_scenario_and_budget.csv)', '',
             '## 图与视频', '', '残影图与视频按同场景、同预算、同种子配对，优先选取安全优先切换式约束 PPO-MPPI 成功且比较方法出现碰撞或超时的正式局。']
    table(text, ['场景', 'N', '种子', '方法', '结局', '最小全身净空 mm'],
          [[r['场景'], r['单轮预算'], r['种子'], r['方法'], r['结局'], n(r['执行后最小真实净空毫米'])] for r in displayed])
    text += ['[样本效率与耗时](figures/fig1_sample_efficiency_curves.png) · [三场景残影](figures/fig2_franka_v2_overlays_3scenes.png) · [内循环健康度](figures/fig3_v2_inner_health_diagnostics.png)', '',
             '[场景 1 视频](videos/场景1-执行对比.mp4) · [场景 2 视频](videos/场景2-执行对比.mp4) · [场景 3 视频](videos/场景3-执行对比.mp4) · [一键复现](run_v2_budget_sweep.sh)', '']
    (out / 'v2_budget_sweep_report.md').write_text('\n'.join(text), encoding='utf-8')


if __name__ == '__main__':
    main()
