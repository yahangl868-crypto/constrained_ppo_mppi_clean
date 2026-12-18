"""从冻结正式轨迹渲染论文图与三段闭环对比视频。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import mujoco
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..planners import ANNEALED, METHODS, SWITCHING
from ..planners.v2_constraints import ESS_LAST, RISK_INITIAL, RISK_SELECTED, SAFETY_UPDATES
from .common import write_csv
from .v2_render import COLORS, SHOW, Recorder, RenderModel, configure_font, read_traces, video
from .v2_runner import read_rows
from .v3_formal import frozen_run
from .v3_scene2 import OUT, assess_passage


def by_method(rows):
    return {(int(row['单轮预算']), row['方法']): row for row in rows}


def overview(config, totals, scenario_rows, target):
    budgets = config['experiment']['budgets']
    scenes = [row['name'] for row in config['scenes']]
    fig, (outcomes, scene_ax, pace) = plt.subplots(1, 3, figsize=(17, 6.1),
                                                   gridspec_kw={'width_ratios': [1, 1.06, 1.22]})
    fig.subplots_adjust(left=.056, right=.943, bottom=.25, top=.80, wspace=.43)
    fig.suptitle('Franka Panda 纯全身避障 · 正式低样本评测', y=.96, fontsize=18, weight='bold')
    by_total = by_method(totals)
    by_scene = {name: by_method([r for r in scenario_rows if r['场景'] == name]) for name in scenes}
    x = np.arange(len(budgets))
    for i, (method, color) in enumerate(zip(METHODS, COLORS)):
        rows = [by_total[n, method] for n in budgets]
        column = x + (i - 2) * .164
        success = [float(r['成功率%']) for r in rows]
        collision = [float(r['碰撞率%']) for r in rows]
        outcomes.bar(column - .038, success, color=color, width=.067)
        outcomes.bar(column + .038, collision, width=.067, facecolor='white', edgecolor=color, hatch='///')
        p50 = np.array([float(r['规划P50毫秒']) for r in rows])
        p90 = np.array([float(r['规划P90毫秒']) for r in rows])
        pace.bar(column, p50, color=color, width=.12, alpha=.68)
        pace.vlines(column, p50, p90, color=color, linewidth=1.8)
        pace.scatter(column, p90, color=color, s=10, zorder=3)
        for pos, high, row in zip(column, p90, rows):
            speed = float(row['相对三轮退火 MPPI P50加速倍数'])
            pace.annotate(f'{speed:.2f}×', (pos, high), xytext=(0, 5), textcoords='offset points',
                          ha='center', va='bottom', rotation=55, fontsize=7, color=color)
    outcomes.set_title('总成功率与碰撞率', weight='bold')
    outcomes.set_ylabel('局数占比（%）')
    outcomes.set_ylim(0, 100)
    outcomes.legend(handles=[Patch(color='#626c76', label='成功'), Patch(facecolor='white', edgecolor='#626c76', hatch='///', label='碰撞')],
                    loc='upper left', frameon=False, ncols=2, fontsize=8)
    pace.set_title('规划耗时与 P50 加速比', weight='bold')
    pace.set_ylabel('单步规划耗时（ms）')
    pace.set_ylim(0, 1.27 * max(float(r['规划P90毫秒']) for r in totals))
    pace.legend(handles=[Patch(color='#77838a', label='P50'), Line2D([], [], color='#77838a', marker='o', linestyle='None', label='P90')],
                loc='upper left', frameon=False, fontsize=8, ncols=2)
    for ax in (outcomes, pace):
        ax.set_xticks(x, [f'N={n}' for n in budgets])
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
    heat = np.array([[float(by_scene[scene][n, method]['成功率%']) for n in budgets for scene in scenes]
                     for method in METHODS])
    mesh = scene_ax.imshow(heat, vmin=0, vmax=100, cmap='YlGnBu', aspect='auto')
    scene_ax.set_title('分场景成功率（%）', weight='bold')
    scene_ax.set_xticks(range(6), [f'场景{i + 1}' for _ in budgets for i in range(3)], fontsize=8)
    scene_ax.set_yticks(range(len(METHODS)), [''] * len(METHODS))
    scene_ax.tick_params(axis='y', length=0)
    for i, color in enumerate(COLORS):
        scene_ax.scatter(-.70, i, s=47, color=color, clip_on=False)
        for j, rate in enumerate(heat[i]):
            scene_ax.text(j, i, f'{rate:.0f}', ha='center', va='center', fontsize=9,
                          color='white' if rate >= 62 else '#132f42')
    scene_ax.axvline(2.5, color='white', linewidth=2.5)
    for i, n in enumerate(budgets):
        scene_ax.text((i + .5) / 2, -.14, f'N={n}', ha='center', transform=scene_ax.transAxes, fontsize=9)
    fig.colorbar(mesh, ax=scene_ax, fraction=.046, pad=.04, ticks=[0, 50, 100])
    fig.legend([Patch(color=c) for c in COLORS], METHODS, ncols=3, frameon=False, loc='lower center',
               bbox_to_anchor=(.5, .025), fontsize=9, columnspacing=2.5)
    fig.savefig(target, dpi=300, facecolor='white')
    plt.close(fig)


def representatives(config, output, rows):
    index = {(r['场景'], int(r['单轮预算']), int(r['种子']), r['方法']): r for r in rows}
    for i, scene in enumerate(config['scenes']):
        candidates = []
        for n in config['experiment']['budgets']:
            for seed in config['experiment']['seeds']:
                group = [index[scene['name'], n, seed, m] for m in SHOW]
                switch = group[-1]
                successful = switch['结局'] == '成功'
                gates = {}
                if i == 1 and successful:
                    with np.load(output / switch['轨迹'], allow_pickle=False) as data:
                        gates = assess_passage(SimpleNamespace(scene=scene), data)
                gap = float(switch['执行后最小真实净空毫米'])
                contrast = sum(r['结局'] != '成功' for r in group[:2])
                score = (successful, len(gates) == 3, contrast, -abs(gap - 40), n, -seed)
                candidates.append((score, group, gates))
        _, group, gates = max(candidates, key=lambda item: item[0])
        yield group, gates


def overlays(config, rows, output, figures, font):
    fig, axs = plt.subplots(3, 3, figsize=(13.9, 12))
    fig.subplots_adjust(left=.06, right=.98, top=.885, bottom=.075, hspace=.23, wspace=.05)
    fig.suptitle('Franka Panda 三场景同种子闭环残影', y=.965, fontsize=18, weight='bold')
    fig.text(.5, .925, '浅色至深色对应轨迹的起点至终点。绿色标记为末端目标，粉色轮廓为动态障碍轨迹。',
             ha='center', color='#415764', fontsize=10)
    videos = output / 'videos'
    videos.mkdir(exist_ok=True)
    selected, traces_to_plot = [], []
    for i, (group, gates) in enumerate(representatives(config, output, rows)):
        traces = read_traces(output, group)
        task = RenderModel(config['scenes'][i], config['physics'])
        with mujoco.Renderer(task.model, width=416, height=320) as renderer:
            recorder = Recorder(task, renderer)
            for j, (ax, (row, data)) in enumerate(zip(axs[i], traces)):
                color = COLORS[METHODS.index(row['方法'])]
                ax.imshow(recorder.overlay(data, color))
                ax.set_axis_off()
                if i == 0:
                    ax.set_title(row['方法'], color=color, fontsize=11, weight='bold')
                status = f"{row['结局']} · {float(row['时长秒']):.2f} s · 净空 {float(row['执行后最小真实净空毫米']):.1f} mm"
                if i == 1 and j == 2 and len(gates) == 3:
                    status += f" · {gates['远沿'][0]:.2f} s 穿缝"
                ax.text(.5, -.035, status, transform=ax.transAxes, ha='center', va='top', fontsize=8.5)
                if j == 0:
                    ax.text(.025, .97, f"{row['场景']}\nN={row['单轮预算']} · 种子 {row['种子']}", transform=ax.transAxes,
                            ha='left', va='top', fontsize=9, bbox={'fc': 'white', 'ec': 'none', 'alpha': .80, 'pad': 3})
            video(recorder, traces, videos / f'场景{i + 1}-执行对比.mp4', font)
        for row in group:
            selected.append({**row, '安全优先切换式约束 PPO-MPPI 过板事件': repr(gates)})
        traces_to_plot.append((*traces[-1], gates))
    fig.savefig(figures / 'fig2_v3_franka_overlays_3scenes.png', dpi=300, facecolor='white')
    plt.close(fig)
    write_csv(output / 'tables/渲染场景索引.csv', selected)
    return traces_to_plot


def diagnostics(config, samples, target):
    fig, axes = plt.subplots(4, 3, figsize=(14.5, 9.9), layout='constrained', sharex='col')
    fig.suptitle(f'{SWITCHING} · 闭环机理诊断', fontsize=17, weight='bold')
    threshold = config['planner']['switch_risk_limit']
    k = config['planner']['switch_updates']
    categories = ('真实全身净空（mm）', '风险 $\\widehat{C}$', '内循环更新次数', '末步 ESS/N（%）')
    for j, (row, data, gates) in enumerate(samples):
        t, d = data['physical_time'], data['diagnostic']
        clear, risk, branch, ess = axes[:, j]
        clear.set_title(f"{row['场景']}\nN={row['单轮预算']} · 种子 {row['种子']} · {row['结局']}", fontsize=10.5)
        clear.plot(t, 1000 * data['clearance'], color='#246b8a', lw=1.5)
        clear.axhline(0, color='#75818a', ls='--', lw=.8)
        risk.plot(t[:-1], d[:, RISK_INITIAL], color='#7b7090', lw=1.1, label='初始风险')
        risk.plot(t[:-1], d[:, RISK_SELECTED], color='#a83c52', lw=1.3, label='所选点风险')
        risk.axhline(threshold, color='#475964', ls='--', lw=1, label='红线 $\\delta$')
        active = d[:, SAFETY_UPDATES]
        branch.bar(t[:-1], k - active, width=float(data['dt']), color='#80a4b1', label='任务分支')
        branch.bar(t[:-1], active, bottom=k - active, width=float(data['dt']), color='#ac3d51', label='保命分支')
        branch.set_yticks(range(k + 1))
        ess.plot(t[:-1], d[:, ESS_LAST], color='#356d59', lw=1.45)
        ess.set_ylim(0, 103)
        ess.set_xlabel('闭环时间（s）')
        if len(gates) == 3:
            first, last = gates['近沿'][0], gates['远沿'][0]
            for ax in axes[:, j]:
                ax.axvspan(first, last, alpha=.15, color='#da9c35')
            clear.text((first + last) / 2, .96, '穿缝', transform=clear.get_xaxis_transform(),
                       color='#73531a', ha='center', va='top', fontsize=8)
    for ax, label in zip(axes[:, 0], categories):
        ax.set_ylabel(label)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(alpha=.22)
    for ax in axes[1:3, -1]:
        ax.legend(loc='upper right', fontsize=8, frameon=False)
    fig.savefig(target, dpi=300, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    output = parser.parse_args().output
    config = frozen_run(output)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    rows = read_rows(output / 'episodes.csv')
    assert len(rows) == 900
    with TemporaryDirectory(prefix='字体-', dir=output) as tmp:
        font = configure_font(Path(tmp))
        overview(config, read_rows(output / 'tables/v3_summary_90ep.csv'), read_rows(output / 'tables/v3_by_scenario.csv'),
                 figures / 'fig1_v3_low_budget_overview.png')
        samples = overlays(config, rows, output, figures, font)
        diagnostics(config, samples, figures / 'fig3_v3_inner_diagnostics.png')


if __name__ == '__main__':
    main()
