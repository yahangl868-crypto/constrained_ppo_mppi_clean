"""根据已冻结实测数据生成三张论文图和切向投影报告。"""
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import jax
import mujoco
import numpy as np
from PIL import Image

from ..envs.franka_v2 import FrankaV2
from ..planners import ANNEALED, METHODS, SWITCHING
from ..planners.v2_constraints import RISK_SELECTED, SAFETY_UPDATES
from .common import write_csv
from .scene2_screening import witness_maneuvers
from .scene2_screening_outputs import goal_pixel, table, fmt
from .v2_render import COLORS, Recorder, RenderModel, configure_font, read_traces
from .v2_runner import read_rows
from .v4_tangential_eval import (ABLATION, BASELINES_FILE, BUDGETS, CANDIDATE, OUT, SEEDS, SWEEP_FILE,
                                 WEIGHT, WEIGHTS, config, episode_key, frozen_weight, verify_history)

FIGURES = ('fig1_alpha_tan_ablation_curves.png', 'fig2_three_scenes_comparison_bars.png', 'fig3_2B_tangential_rescue_overlay.png')
ORDER = (*METHODS, ABLATION)
PALETTE = (*COLORS, '#64727e')
STATS = ('成功率%', '碰撞率%', '成功局到达时间中位数秒')


def numeric(value):
    return float(value) if value != '' else np.nan


def ablation_plot(cfg, summary, winner, target):
    index = {(r['场景'], r['单轮预算'], float(r[WEIGHT])): r for r in summary}
    fig, axes = plt.subplots(3, 3, figsize=(14.2, 9.9), sharex=True, layout='constrained')
    fig.suptitle('切向安全优先切换式约束 PPO-MPPI · 权重消融', fontsize=17, weight='bold')
    names = [s['name'] for s in cfg['scenes']]
    for i, name in enumerate(names):
        for j, (column, title) in enumerate(zip(STATS, ('成功率（%）', '碰撞率（%）', '成功局到达时间中位数（s）'))):
            ax = axes[i, j]
            ax.axvline(winner, color='#96a4ad', lw=1, ls=':')
            has_arrival = False
            for n, color, mark in zip(BUDGETS, ('#29778a', '#b8485a'), ('o', 's')):
                values = np.array([numeric(index[name, str(n), w][column]) for w in WEIGHTS])
                has_arrival |= bool(np.isfinite(values).any())
                ax.plot(WEIGHTS, values, marker=mark, markersize=4.4 if n == 64 else 5.6,
                        markerfacecolor=color if n == 64 else 'none', color=color, lw=1.6,
                        label=f'N={n}', ls='-' if n == 64 else '--')
            if j < 2:
                ax.set_ylim(-5, 105)
                ax.set_yticks(range(0, 101, 25))
            elif not has_arrival:
                ax.text(.5, .5, '两档均无成功局', ha='center', va='center', transform=ax.transAxes, color='#536575')
                ax.set_ylim(0, 9)
            else:
                ax.set_ylim(0, 9.4)
            if i == 0:
                ax.set_title(title, fontsize=11, weight='bold')
            if j == 0:
                ax.set_ylabel(name, fontsize=9.5)
            if i == 2:
                ax.set_xlabel(r'切向权重 $\alpha_{\mathrm{tan}}$')
                ax.set_xticks(WEIGHTS, [f'{w:.2f}' for w in WEIGHTS])
            ax.set_axisbelow(True)
            ax.grid(alpha=.23)
            ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend([*handles, Line2D([], [], color='#96a4ad', ls=':')],
               [*labels, f'冻结权重 {winner:.2f}'], loc='outside lower center', ncols=3, frameon=False)
    fig.savefig(target, dpi=300, facecolor='white')
    plt.close(fig)


def comparison_plot(cfg, rows, target):
    lookup = {(r['场景'], int(r['单轮预算']), r['方法']): r for r in rows}
    fig, axgrid = plt.subplots(3, 3, figsize=(14.8, 10.5), layout='constrained')
    fig.suptitle('三场景六组低样本对照 · 每方法每场景每档 10 局', fontsize=17, weight='bold')
    x = np.array([0., 1.])
    for i, scene in enumerate(s['name'] for s in cfg['scenes']):
        for j, (key, title) in enumerate(zip(('成功率%', '碰撞率%', '规划P50毫秒'), ('成功率（%）', '碰撞率（%）', '闭环单步规划（ms）'))):
            ax = axgrid[i, j]
            for k, (label, ink) in enumerate(zip(ORDER, PALETTE)):
                data = [lookup[scene, n, label] for n in BUDGETS]
                xs = x + (k - 2.5) * .135
                values = [float(r[key]) for r in data]
                ax.bar(xs, values, width=.119, color=ink if label != ABLATION else 'white',
                       edgecolor=ink, hatch='///' if label == ABLATION else None, lw=.9)
                if j == 2:
                    p90 = [float(r['规划P90毫秒']) for r in data]
                    ax.vlines(xs, values, p90, color=ink, lw=1.)
                    ax.scatter(xs, p90, color=ink, s=9, zorder=3)
                else:
                    ax.scatter(xs, [0] * len(xs), color=ink, s=7, clip_on=False)
            if i == 0:
                ax.set_title(title, fontsize=11, weight='bold')
            if j == 0:
                ax.set_ylabel(scene, fontsize=9.5)
            if j < 2:
                ax.set_ylim(0, 105)
                ax.set_yticks(range(0, 101, 25))
            ax.set_xlim(-.49, 1.49)
            ax.set_xticks(x, [f'N={n}' for n in BUDGETS])
            ax.grid(axis='y', alpha=.25)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
    legend = [Patch(facecolor=ink if label != ABLATION else 'white', edgecolor=ink, hatch='///' if label == ABLATION else None)
              for label, ink in zip(ORDER, PALETTE)]
    fig.legend([*legend, Line2D([], [], marker='o', color='#535f66', ls='None', ms=3)], [*ORDER, '耗时 P90（柱为 P50）'],
               loc='outside lower center', ncols=3, frameon=False, fontsize=8.5)
    fig.savefig(target, dpi=300, facecolor='white')
    plt.close(fig)


def choose_overlay(cfg, output, rows, winner):
    scene = cfg['scenes'][1]['name']
    idx = {(r['种子'], float(r[WEIGHT])): r for r in rows if r['场景'] == scene and r['单轮预算'] == '64'}
    options = []
    task = FrankaV2(cfg, 1)
    fk = jax.jit(task.fk)
    length = cfg['experiment']['max_steps'] + 1
    for seed in map(str, SEEDS):
        zero, selected = idx[seed, 0.], idx[seed, winner]
        with np.load(output / selected['轨迹'], allow_pickle=False) as trajectory:
            q = trajectory['qpos']
            padded = np.pad(q, ((0, length - len(q)), (0, 0)), mode='edge')
            body = np.asarray(fk(padded)[0])[:len(q)]
            exact, events = witness_maneuvers('2B', task.scene, {'site': trajectory['site'], 'body': body})
            best = float(np.linalg.norm(trajectory['site'] - trajectory['site_goal'], axis=1).min())
        success = selected['结局'] == '成功'
        zero_timeout = zero['结局'] == '超时'
        score = (success and exact and zero_timeout, success and zero_timeout, success,
                 selected['结局'] != '碰撞', zero_timeout, -float(selected['最终末端误差毫米']), -best, -int(seed))
        options.append((score, [zero, {**selected, '方法': SWITCHING}], exact, events))
    _, selected, exact, events = max(options, key=lambda x: x[0])
    write_csv(output / 'tables/2B展示同种子索引.csv', [{**r, '冻结权重轨迹越台钻梁三标记核验': exact} for r in selected])
    return read_traces(output, selected), exact, events


def rescue_plot(cfg, records, target):
    figure = plt.figure(figsize=(13.5, 11), layout='constrained')
    grid = figure.add_gridspec(3, 2, height_ratios=(1.77, 1., 1.))
    plots = [[figure.add_subplot(grid[i, j]) for j in range(2)] for i in range(3)]
    example = records[0][0]
    figure.suptitle(f"2B 立体高低交错穿障 · N=64 · 同种子 {example['种子']}", fontsize=17, weight='bold')
    task = RenderModel(cfg['scenes'][1], cfg['physics'])
    colors = (PALETTE[-1], PALETTE[-2])
    with mujoco.Renderer(task.model, width=590, height=360) as renderer:
        view = Recorder(task, renderer)
        view.camera.lookat[:] = [.30, .01, .46]
        view.camera.azimuth = 37
        view.camera.elevation = -31
        view.camera.distance = 2.15
        reference = records[0][1]
        pixel = goal_pixel(view, reference['qpos'][0], reference['physical_time'][0])
        for ink, ax, (row, trace) in zip(colors, plots[0], records):
            ax.imshow(view.overlay(trace, ink))
            ax.scatter(*pixel, s=45, facecolors='none', edgecolors='white', linewidths=2.)
            ax.scatter(*pixel, s=45, facecolors='none', edgecolors='#117a49', linewidths=1.)
            ax.set_title(f"{row['方法']}\n切向权重 {float(row[WEIGHT]):.2f} · {row['结局']} · 最终误差 {float(row['最终末端误差毫米']):.1f} mm",
                         color=ink, fontsize=10, weight='bold')
            ax.set_axis_off()
    clearance, risk, safety, error = (*plots[1], *plots[2])
    for ink, (row, trace) in zip(colors, records):
        t, d = trace['physical_time'], trace['diagnostic']
        label = row['方法']
        clearance.plot(t, trace['clearance'] * 1000, label=label, color=ink, lw=1.5)
        risk.plot(t[:-1], d[:, RISK_SELECTED], color=ink, lw=1.5)
        safety.step(t[:-1], d[:, SAFETY_UPDATES], where='post', color=ink, lw=1.2)
        error.plot(t, 1000 * np.linalg.norm(trace['site'] - trace['site_goal'], axis=1), color=ink, lw=1.5)
    clearance.axhline(0, color='#5c6970', ls=':', lw=.8)
    risk.axhline(cfg['planner']['switch_risk_limit'], color='#5c6970', ls='--', lw=.9, label=r'红线 $\delta=0.08$')
    error.axhline(cfg['task']['goal_tolerance'] * 1000, color='#5c6970', ls='--', lw=.9)
    risk.legend(loc='upper right', frameon=False, fontsize=8)
    safety.set_yticks(range(cfg['planner']['switch_updates'] + 1))
    for ax, title, unit in zip((clearance, risk, safety, error),
                               ('真实全身净空', r'执行所选点的风险雷达 $\widehat{C}$', '安全分支触发', '末端到目标距离'),
                               ('mm', '无量纲', '每步内循环次数', 'mm')):
        ax.set_title(title, fontsize=10, weight='bold')
        ax.set_ylabel(unit)
        ax.set_xlabel('闭环时间（s）')
        ax.set_xlim(0, max(r[1]['physical_time'][-1] for r in records) + .02)
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[['right', 'top']].set_visible(False)
    handles, labels = clearance.get_legend_handles_labels()
    figure.legend(handles, labels, loc='outside lower center', ncols=2, frameon=False, fontsize=8.5)
    figure.savefig(target, dpi=300, facecolor='white')
    plt.close(figure)


def outcome(r):
    return ' / '.join(f"{r[key + '局']}（{fmt(r[key + '率%'], 0)}%）" for key in ('成功', '碰撞', '超时'))


def summarize_report(output, cfg, winner, scan, six, synchronized, paired, exact, events):
    selected_path = f'[冻结候选配置]({CANDIDATE.name})'
    frozen = json.loads((output / 'logs/权重冻结.json').read_text(encoding='utf-8'))
    checks = json.loads((output / 'logs/unit_checks.json').read_text(encoding='utf-8'))
    verified = json.loads((output / 'logs/历史与源码完整性.json').read_text(encoding='utf-8'))
    scenes = [s['name'] for s in cfg['scenes']]
    total = {float(r[WEIGHT]): r for r in scan if r['场景'] == '三场景合计'}
    old, choice = total[0.], total[winner]
    report = ['# 切向安全优先切换式约束 PPO-MPPI', '',
              f"**冻结权重为 {winner:.2f}。** 跨三场景两档预算成功 {choice['成功局']}/60 局，碰撞 {choice['碰撞局']}/60 局。无切向投影消融成功 {old['成功局']}/60 局，碰撞 {old['碰撞局']}/60 局。 {selected_path}",
              '',
              f"完成 300 局权重扫描与 240 局基线实测。六组横向表复用扫描中的两组闭环记录，按 360 局次汇总。全部运行使用设计种子 0–9。设备为 {checks['设备']}。",
              f"v2 冻结配置 SHA-256 为 `{verified['v2 配置 SHA-256']}`。冻结候选 SHA-256 为 `{frozen['候选配置 SHA-256']}`。冻结参数、历史和其他源码共 {verified['哈希保持一致']} 个文件通过哈希复核。",
              '',
              '## 实现与逐位核验',
              '',
              '风险不高于 0.08 时使用任务代理上升方向。超标时扣除任务梯度在安全梯度上的负向投影，按两者范数比例缩放后叠加到安全上升方向。范数保护阈值为 $10^{-8}$。现有 Adam 对代理目标执行梯度上升。末步仍从全部四个迭代点中选取可行且任务代理分最高者，全部超标时取风险最低点。']
    report += table(['切向权重', '35 维样本', '内积减安全范数平方最小值', '实测余弦下限', '理论下限'],
                    [[fmt(r[WEIGHT]), r['样本数'], f"{r['内积减安全范数平方最小值']:.2e}",
                      fmt(r['余弦最小值'], 6), fmt(r['余弦理论下界'], 6)] for r in checks['数学性质']['逐权重']])
    regression = checks['零权重归档回归']['核验']
    report += [f"2B、N=64、种子 0 的首动作和全部 {regression[0]['控制步']} 步执行动作、关节状态、末端轨迹和净空与归档逐位一致。开启切向诊断后，原有浮点诊断量的最大绝对差为 {regression[1]['既有诊断最大绝对误差']:.2e}。 [核验明细](logs/unit_checks.json)",
               '',
               '## 权重扫描与冻结',
               '',
               '选型依次比较碰撞局数、成功局数、执行后最小净空中位数和成功局到达时间中位数。前述指标全部相同时取较小权重。']
    report += table(['切向权重', '成功 / 碰撞 / 超时', '到达中位数 s', '末端误差 mm', '执行后净空 mm',
                     '末步 ESS/N %', '第 0 点回选 %', '安全触发步 %', '冲突梯度 %', '投影前 / 后余弦'],
                    [[fmt(w), outcome(total[w]), *(fmt(total[w][key]) for key in
                      ('成功局到达时间中位数秒', '最终末端误差中位数毫米', '执行后单局最小全身净空中位数毫米',
                       '末步ESS占比中位数%', '第0点回选占比%', '保命或增广触发控制步占比%', '冲突梯度占比%')),
                      ' / '.join(fmt(total[w][key], 3) for key in ('投影前余弦中位数', '投影后余弦中位数'))] for w in WEIGHTS])
    replay_diff = sum(int(r['诊断回放分支次数差异控制步']) for r in total.values())
    report += ['投影诊断使用同一控制步的状态、样条均值和抽样密钥独立回放。冲突梯度占比按安全分支内循环迭代计。投影前后余弦只统计范数大于阈值的方向。权重 0 的投影后余弦用于对照原梯度分量，执行更新仍为纯安全上升方向。',
               f'在全部 300 局扫描中，诊断回放与实际规划的安全分支次数相差的控制步共有 {replay_diff} 步。',
               '',
               '### 选中权重与无切向投影对照']
    scene_groups = {(r['场景'], r['单轮预算'], r['方法']): r for r in six}
    report += table(['场景', 'N', f'{ABLATION} 成功 / 碰撞 / 超时', '冻结权重成功 / 碰撞 / 超时', '冻结权重执行后净空 mm'],
                    [[name, n, outcome(scene_groups[name, str(n), ABLATION]), outcome(scene_groups[name, str(n), SWITCHING]),
                      fmt(scene_groups[name, str(n), SWITCHING]['执行后单局最小全身净空中位数毫米'])]
                     for name, n in product(scenes, BUDGETS)])
    if winner == 0.:
        report += ['冻结权重为 0.00，横向表中两项切换式记录使用同一组 60 局执行结果。']
    report += ['', '## 六组横向对照', '',
               '三轮退火 MPPI 在两档分别执行 192、384 条前向仿真。执行后净空剔除初始状态，先取每局最小值，再取组内中位数。闭环规划分位数按组内全部控制步汇总。']
    report += table(['场景', 'N', '方法', '前向数/步', '成功 / 碰撞 / 超时', '到达 s', '末端误差 mm',
                     '执行后净空 mm', '闭环 P50 / P90 ms', f'相对{ANNEALED} P50 / P90'],
                    [[r[k] for k in ('场景', '单轮预算', '方法', '每步总前向数')] + [outcome(r)] +
                     [fmt(r[k]) for k in ('成功局到达时间中位数秒', '最终末端误差中位数毫米', '执行后单局最小全身净空中位数毫米')] +
                     [' / '.join(fmt(r[f'规划P{p}毫秒'], 3) for p in (50, 90)),
                      ' / '.join(fmt(r[f'相对{ANNEALED} P{p}加速倍数']) + '×' for p in (50, 90))] for r in six])
    report += ['## 完整规划同步计时', '',
               '每种场景、预算和计时方法先预热 4 次，再做 17 次设备同步计时。计时使用正常规划入口。新增逐迭代统计用于消融记录。']
    measured = [r for r in synchronized if r['方法'] == SWITCHING]
    report += table(['场景', 'N', '冻结权重同步 P50 / P90 ms', '相比无切向 P50 / P90 增量 ms', f'相对{ANNEALED} P50 / P90'],
                    [[r['场景'], r['单轮预算'], ' / '.join(fmt(r[f'同步规划P{p}毫秒'], 3) for p in (50, 90)),
                      ' / '.join(f"{float(r[f'相对{ABLATION} P{p}增量毫秒']):+.3f}" for p in (50, 90)),
                      ' / '.join(fmt(r[f'相对{ANNEALED} 同步P{p}加速倍数']) + '×' for p in (50, 90))] for r in measured])
    zero, selected = [r for r, _ in paired]
    report += ['## 2B 同种子轨迹',
               '',
               f"图 3 使用 N=64、种子 {zero['种子']}。无切向投影消融结局为{zero['结局']}，末端误差 {fmt(zero['最终末端误差毫米'])} mm。冻结权重结局为{selected['结局']}，末端误差 {fmt(selected['最终末端误差毫米'])} mm。"]
    if exact:
        report += [f"冻结权重轨迹的腕部第 {events['腕部越台步']} 步越台，第 {events['腕部钻梁步']} 步钻梁。末端与前臂也通过相同的动作顺序核验。"]
    else:
        report += ['按障碍横向范围检查末端、前臂与腕部时，冻结权重示例的三处标记未同时完成顺序越台、钻梁。']
    if not any(r['场景'] == scenes[1] and r['单轮预算'] == '64' and r['方法'] == SWITCHING and int(r['成功局']) > 0 for r in six):
        report += ['2B 的 N=64 冻结权重组未出现成功局，图 3 展示同种子实际对照轨迹及其诊断。']
    report += ['', f'[权重消融](figures/{FIGURES[0]}) · [三场景六组对照](figures/{FIGURES[1]}) · [2B 同种子残影和诊断](figures/{FIGURES[2]})',
               '', f'[逐局扫描]({SWEEP_FILE}) · [逐局基线]({BASELINES_FILE}) · [权重汇总](tables/alpha_sweep_summary.csv) · [横向明细](tables/six_way_comparison_design_seeds.csv) · [内部诊断](tables/tangential_inner_diagnostics.csv) · [同步计时明细](tables/synchronous_gpu_timing.csv)']
    (output / 'v4_tangential_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    output = parser.parse_args().output
    winner = frozen_weight(output)
    cfg = config(winner)
    episodes = read_rows(output / SWEEP_FILE)
    baseline = read_rows(output / BASELINES_FILE)
    scan = read_rows(output / 'tables/alpha_sweep_summary.csv')
    six = read_rows(output / 'tables/six_way_comparison_design_seeds.csv')
    speed = read_rows(output / 'tables/synchronous_gpu_timing.csv')
    assert len(episodes) == len({episode_key(r) for r in episodes}) == 300
    assert len(baseline) == len({episode_key(r) for r in baseline}) == 240
    assert len(scan) == 50 and len(six) == 36 and len(speed) == 18
    assert sum(int(r['局数']) for r in six) == 360
    verify_history(output)
    paths = [output / 'figures' / f for f in FIGURES]
    with TemporaryDirectory(prefix='字体-', dir=output) as temp:
        configure_font(Path(temp))
        ablation_plot(cfg, scan, winner, paths[0])
        comparison_plot(cfg, six, paths[1])
        records, exact, events = choose_overlay(cfg, output, episodes, winner)
        rescue_plot(cfg, records, paths[2])
    for path in paths:
        with Image.open(path) as image:
            assert image.format == 'PNG' and min(image.size) >= 1200 and all(abs(v - 300) < .1 for v in image.info['dpi'])
            image.verify()
    summarize_report(output, cfg, winner, scan, six, speed, records, exact, events)


if __name__ == '__main__':
    main()
