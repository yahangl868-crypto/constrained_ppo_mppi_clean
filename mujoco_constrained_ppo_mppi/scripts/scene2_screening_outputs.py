"""根据场景 2 候选实测产生选型报告与 300 DPI 图。"""
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import jax
import mujoco
import numpy as np
from PIL import Image

from ..envs.franka_v2 import FrankaV2
from ..planners import ANNEALED, METHODS, ORDINARY, STATIC, SWITCHING
from .common import write_csv, write_json
from .scene2_screening import BUDGETS, CANDIDATES, EPISODES, OUT, SEEDS, experiment, history, key, require_geometry, roster, witness_maneuvers
from .v2_render import COLORS, SHOW, Recorder, RenderModel, configure_font, read_traces
from .v2_runner import read_rows

FIGURES = ('fig1_candidates_bars_n64_n128.png', 'fig2_candidates_overlays_2A_2B.png')
CANDIDATE_COLORS = ('#2d6e99', '#aa5436')


def bars(summary, target):
    lookup = {(r['场景'].split()[0], int(r['单轮预算']), r['方法']): r for r in summary}
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(15.7, 6.3))
    fig.subplots_adjust(left=.24, right=.97, top=.84, bottom=.19, wspace=.15)
    fig.suptitle('Franka Panda 场景 2 候选 · 低样本闭环筛选', fontsize=17, weight='bold', y=.962)
    positions = np.arange(len(METHODS))
    legend = []
    for ax, n in zip(axes, BUDGETS):
        for i, (candidate, color) in enumerate(zip(CANDIDATES, CANDIDATE_COLORS)):
            rows = [lookup[candidate, n, method] for method in METHODS]
            for j, label in enumerate(('成功', '碰撞')):
                y = positions + .17 * (2 * i + j - 1.5)
                values = [float(row[label + '率%']) for row in rows]
                ax.barh(y, values, height=.14, color=color if j == 0 else 'white', edgecolor=color,
                        linewidth=1., hatch=None if j == 0 else '////')
                for pos, value in zip(y, values):
                    if value:
                        ax.annotate(f'{value:.0f}', (value, pos), xytext=(3, 0), textcoords='offset points',
                                    va='center', ha='left', fontsize=7, color=color)
                if n == BUDGETS[0]:
                    legend.append(Patch(facecolor=color if j == 0 else 'white', edgecolor=color,
                                        hatch=None if j == 0 else '////', label=f'{candidate} {label}'))
        ax.set_title(f'N = {n} · 每组 10 局', weight='bold', fontsize=13)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_xlim(0, 107)
        ax.set_ylim(len(METHODS) - .48, -.56)
        ax.set_xlabel('局数占比（%）')
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#adbac1', alpha=.40)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(positions, METHODS, fontsize=10)
    for tick, color in zip(axes[0].get_yticklabels(), COLORS):
        tick.set_color(color)
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.59, .032), ncol=4, frameon=False, fontsize=9)
    fig.savefig(target, dpi=300, facecolor='white')
    plt.close(fig)


def representative(rows, candidate, verified_paths):
    matched = {key(r): r for r in rows if r['候选'] == candidate}
    scene, _, _, _ = next(iter(matched))
    rank = {'碰撞': 0, '超时': 1, '成功': 2}
    candidates = []
    for n, seed in product(BUDGETS, SEEDS):
        group = [matched[scene, n, method, seed] for method in SHOW]
        ours, others = group[-1], group[:2]
        passed = rank[ours['结局']]
        wins = sum(passed > rank[r['结局']] for r in others)
        loss = sum(passed < rank[r['结局']] for r in others)
        distinct_failures = len({r['结局'] for r in others if r['结局'] != '成功'})
        position = -float(ours['最终末端误差毫米'])
        score = (passed, wins, -loss, distinct_failures, position, -seed, n)
        if candidate == '2B':
            full_crossings = [r for r in group if r['轨迹'] in verified_paths]
            success_count = sum(r['结局'] == '成功' for r in group)
            error = min((float(r['最终末端误差毫米']) for r in full_crossings), default=np.inf)
            score = (bool(full_crossings), 0 < success_count < len(group), success_count == 1, -error, *score)
        candidates.append((score, group))
    return max(candidates, key=lambda item: item[0])[1]


def goal_pixel(recorder, q, time):
    model, renderer = recorder.task.model, recorder.renderer
    goal = model.geom('目标').id
    groups = recorder.options.geomgroup.copy()
    old_group = model.geom_group[goal]
    try:
        model.geom_group[goal] = 5
        recorder.options.geomgroup[:] = 0
        recorder.options.geomgroup[5] = 1
        renderer.enable_segmentation_rendering()
        recorder.scene(q, time)
        y, x = np.nonzero(renderer.render()[:, :, 0] == goal)
    finally:
        renderer.disable_segmentation_rendering()
        recorder.options.geomgroup[:] = groups
        model.geom_group[goal] = old_group
    assert len(x) > 0, '该相机未覆盖目标点'
    return float(x.mean()), float(y.mean())


def overlays(rows, output, target, verified_paths):
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.8))
    fig.subplots_adjust(left=.045, right=.968, top=.82, bottom=.095, hspace=.27, wspace=.055)
    fig.suptitle('场景 2 双候选 · 同种子全身轨迹残影', fontsize=18, weight='bold', y=.959)
    fig.text(.5, .902, '浅色至深色对应轨迹从起点到终点，绿圈标示末端目标的相机投影。',
             ha='center', color='#465969', fontsize=9.5)
    chosen = []
    for i, candidate in enumerate(CANDIDATES):
        config = experiment(output, candidate)
        selected = representative(rows, candidate, verified_paths)
        chosen.extend(selected)
        traces = read_traces(output, selected)
        task = RenderModel(config['scenes'][1], config['physics'])
        with mujoco.Renderer(task.model, width=580, height=410) as renderer:
            canvas = Recorder(task, renderer)
            if candidate == '2A':
                canvas.camera.lookat[:] = [.32, -.16, .54]
                canvas.camera.azimuth = 155
                canvas.camera.elevation = -41
                canvas.camera.distance = 2.23
            else:
                canvas.camera.lookat[:] = [.35, .01, .44]
                canvas.camera.azimuth = 36
                canvas.camera.elevation = -26
                canvas.camera.distance = 2.02
            reference = traces[0][1]
            target_pixel = goal_pixel(canvas, reference['qpos'][0], reference['physical_time'][0])
            for j, (ax, (row, data)) in enumerate(zip(axes[i], traces)):
                color = COLORS[METHODS.index(row['方法'])]
                ax.imshow(canvas.overlay(data, color))
                ax.scatter(*target_pixel, s=50, facecolors='none', edgecolors='white', linewidths=2., zorder=4)
                ax.scatter(*target_pixel, s=50, facecolors='none', edgecolors='#00834c', linewidths=1., zorder=5)
                ax.set_axis_off()
                if i == 0:
                    ax.set_title(row['方法'], color=color, fontsize=11, weight='bold')
                if j == 0:
                    ax.text(.018, .98, f"{row['场景']}\nN={row['单轮预算']} · 种子 {row['种子']}",
                            transform=ax.transAxes, ha='left', va='top', fontsize=9,
                            bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .90, 'pad': 4})
                ax.text(.5, -.042, f"{row['结局']} · {float(row['时长秒']):.2f} s · 全身净空 {float(row['执行后最小真实净空毫米']):.1f} mm",
                        transform=ax.transAxes, ha='center', va='top', fontsize=9, color='#233943')
    fig.savefig(target, dpi=300, facecolor='white')
    plt.close(fig)
    write_csv(output / 'tables/渲染场景索引.csv', chosen)
    return chosen


def table(headers, rows):
    return ['', '| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows], '']


def fmt(x, digits=2):
    return f'{float(x):.{digits}f}' if x != '' else '—'


def choose_candidate(compare, summary):
    ordering = ['至少一种控制器在摸底中完成到达',
                '安全优先切换式约束 PPO-MPPI 在至少一局中成功到达',
                '安全优先切换式约束 PPO-MPPI 两档合计碰撞局数少',
                '安全优先切换式约束 PPO-MPPI 两档合计成功局数多',
                '两档对普通 MPPI 和原静态加权单轮约束 PPO-MPPI 的成功率差合计高',
                '两档对三轮退火 MPPI 的配对净胜局数多', '两档对三轮退火 MPPI 的 P50 加速比均值高']
    terms = [f'相对{m}成功率差百分点' for m in (ORDINARY, STATIC)]
    scores = []
    for candidate in CANDIDATES:
        rs = [r for r in compare if r['候选'] == candidate]
        successful = sum(int(r['成功局']) for r in rs)
        attainable = any(int(r['成功局']) > 0 for r in summary if r['场景'].startswith(candidate + ' '))
        values = (attainable, successful > 0, -sum(int(r['碰撞局']) for r in rs), successful,
                  sum(float(r[k]) for r, k in product(rs, terms)),
                  sum(int(r[f'相对{ANNEALED}胜']) - int(r[f'相对{ANNEALED}负']) for r in rs),
                  float(np.mean([float(r[f'相对{ANNEALED} P50加速倍数']) for r in rs])))
        scores.append((values, candidate))
    first, second = sorted(scores, reverse=True)
    decision = next((label for a, b, label in zip(first[0], second[0], ordering) if a != b), '各项相同，按候选编号顺序选取')
    if first[0] == second[0]:
        return CANDIDATES[0], decision, ordering
    return first[1], decision, ordering


def successful_motion(output, rows):
    task = FrankaV2(experiment(output, '2B'), 1)
    length = task.config['experiment']['max_steps'] + 1
    forward_kinematics = jax.jit(task.fk)
    checks = []
    for row in rows:
        if row['候选'] != '2B' or row['结局'] != '成功':
            continue
        with np.load(output / row['轨迹'], allow_pickle=False) as trajectory:
            q = trajectory['qpos']
            padded = np.pad(q, ((0, length - len(q)), (0, 0)), mode='edge')
            body = np.asarray(forward_kinematics(padded)[0])[:len(q)]
            ordered, details = witness_maneuvers('2B', task.scene, {'site': trajectory['site'], 'body': body})
        checks.append({**{k: row[k] for k in ('方法', '单轮预算', '种子', '轨迹')}, '三处标记均按顺序越台钻梁': ordered, **details})
    if checks:
        write_csv(output / 'tables/2B_successful_motion_check.csv', checks)
    return checks


def write_report(output, geometry, summary, compare, selected, successful_paths):
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    winner, driving, ordering = choose_candidate(compare, summary)
    item = next(r for r in geometry if r['候选'] == winner)
    chosen_config = f'configs/candidate_{winner}.yaml'
    all_successes = {candidate: sum(int(r['成功局']) for r in summary if r['场景'].startswith(candidate + ' '))
                     for candidate in CANDIDATES}
    write_json(output / '选定场景.json', {'正式场景2选定候选': winner, '场景名称': item['场景'], '配置': chosen_config,
                                      '候选配置 SHA-256': item['候选配置 SHA-256'], '决定指标': driving, '选择顺序': ordering})
    report = ['# Franka Panda 场景 2 双候选快速筛选', '',
              f"**正式场景 2 选定 {item['场景']}。** 2A 的五种方法合计成功 {all_successes['2A']}/100 局，2B 为 {all_successes['2B']}/100 局。 [{item['场景']}配置]({chosen_config})",
              '',
              f"200 局涵盖两个候选、五种冻结方法、N=64 和 N=128，以及独立设计种子 0–9。每组 10 局。三轮退火 MPPI 每步分别执行 192 和 384 条前向仿真。GPU 为 {manifest['设备']}。",
              f"v2 冻结配置 SHA-256 为 `{manifest['v2 SHA-256']}`。两份历史归档、控制器、环境和模型相关资产共 {manifest['已核验历史与控制器文件数']} 个文件通过 SHA-256 核对。",
              '',
              '## 几何与参考伺服验收', '',
              '参考路径沿关节路点逐段采样，每段 501 个构型。两条直线各以 301 个构型计算机器人原生网格与场景障碍的穿透。参考闭环复用冻结位置伺服，末端连续 3 步进入 50 mm 容差后记为到达。']
    report += table(['候选', '限位', '起点 / 目标净空 mm', '末端弦长 m', '关节 / 末端直线穿透 mm',
                     '球串 / 原生参考净空 mm', '到达步数', '动作核验'],
                    [[r['场景'], '通过' if r['关节限位通过'] == 'True' else '未通过',
                      ' / '.join(fmt(r[k]) for k in ('起点净空毫米', '目标净空毫米')), fmt(r['末端弦长米'], 3),
                      ' / '.join(fmt(r[k]) for k in ('关节直线穿透毫米', '末端直线穿透毫米')),
                      ' / '.join(fmt(r[k]) for k in ('参考球串净空毫米', '参考原生闭环净空毫米')),
                      r['参考闭环到达步数'], '通过' if r['无大臂死卡与动作核验'] == 'True' else '未通过'] for r in geometry])
    a, b = (json.loads((output / r['参考动作事件']).read_text(encoding='utf-8')) for r in geometry)
    report += [f"2A 的径向双板通道净宽 {fmt(a['通道净宽毫米'], 0)} mm。末端第 {a['末端侧绕柱步']} 步从靠底座一侧绕过入口柱，第 {a['末端入廊步']} 步进入通道。腕部和前臂分别在第 {a['腕部入廊步']}、{a['前臂入廊步']} 步进入。",
               f"2B 的腕部以 {fmt(b['腕部越台高度米'], 3)} m 越过 {fmt(b['挡台上沿米'], 3)} m 挡台，再以 {fmt(b['腕部钻梁高度米'], 3)} m 从下沿高 {fmt(b['横梁下沿米'], 3)} m 的横梁下穿过。末端和前臂也按相同顺序越台、钻梁。",
               '',
               '## 两档预算完整战绩', '',
               '执行后净空为每局第 1 步起全身最小净空的组内中位数。规划耗时和内循环指标按组内全部控制步统计。']
    earlier = output / 'design_review/2B_initial/episodes_screening.csv'
    if earlier.exists():
        index = report.index('## 两档预算完整战绩')
        report[index:index] = ['首版 2B 轨迹复核发现靠底座一侧的绕行。挡台内缘从 x=0.312 m 延伸至 x=0.120 m，横梁内缘从 x=0.307 m 延伸至 x=0.060 m，下沿从 0.735 m 调整至 0.780 m。下表使用调整后的 2B 重新实测结果。 [首版设计核查数据](design_review/2B_initial/episodes_screening.csv)', '']
    if successful_paths:
        index = report.index('## 两档预算完整战绩')
        exact = sum(x['三处标记均按顺序越台钻梁'] for x in successful_paths)
        report[index:index] = [f'新版 2B 共 {len(successful_paths)} 局成功。在挡台与横梁的横向覆盖范围内，末端、前臂与腕部三处标记均依次越台和钻梁的有 {exact} 局。 [实际轨迹动作核查](tables/2B_successful_motion_check.csv)', '']
    summary_rows = []
    for r in summary:
        counts = [f"{r[k + '局']}（{fmt(r[k + '率%'], 0)}%）" for k in ('成功', '碰撞', '超时')]
        summary_rows.append([r['场景'], r['单轮预算'], r['方法'], r['每步总前向数'], *counts,
                             *(fmt(r[k]) for k in ('成功局到达时间中位数秒', '最终末端误差中位数毫米', '执行后单局最小全身净空中位数毫米')),
                             ' / '.join(fmt(r[f'规划P{p}毫秒'], 3) for p in (50, 90)),
                             ' / '.join(fmt(r[f'相对{ANNEALED} P{p}加速倍数']) + '×' for p in (50, 90))])
    report += table(['候选场景', 'N', '方法', '前向数/步', '成功', '碰撞', '超时', '到达 s', '末端误差 mm',
                     '执行后净空 mm', '规划 P50 / P90 ms', f'相对{ANNEALED} P50 / P90'], summary_rows)
    report += ['## 选型区分度', '',
               f'对照主体为{SWITCHING}。同种子配对按成功、超时、碰撞依次计胜，结局相同计平。成功率差单位为百分点。']
    for candidate in CANDIDATES:
        group = [r for r in compare if r['候选'] == candidate]
        success = sum(int(r['成功局']) for r in group)
        collisions = sum(int(r['碰撞局']) for r in group)
        report.append(f'{candidate} 两档合计 {success}/20 局成功，{collisions}/20 局碰撞。')
    report += table(['候选', 'N', '本方成功 / 碰撞', f'相对{ORDINARY}', f'相对{STATIC}',
                     f'相对{ANNEALED}成功率差', f'相对{ANNEALED}胜 / 平 / 负', f'相对{ANNEALED} P50 / P90'],
                    [[r['候选'], r['单轮预算'], f"{r['成功局']} / {r['碰撞局']}",
                      *(f"{float(r[f'相对{m}成功率差百分点']):+.0f}" for m in (ORDINARY, STATIC, ANNEALED)),
                      ' / '.join(r[f'相对{ANNEALED}{k}'] for k in ('胜', '平', '负')),
                      ' / '.join(fmt(r[f'相对{ANNEALED} P{p}加速倍数']) + '×' for p in (50, 90))] for r in compare])
    report += ['选型依次比较' + '、'.join(ordering) + '。', '',
               '## 内循环健康度']
    inner = read_rows(output / 'tables/screening_inner_diagnostics.csv')
    report += table(['候选场景', 'N', '方法', '控制步数', '末步 ESS/N 中位数 %', '第 0 点回选 %', '保命或增广触发 %'],
                    [[r[k] for k in ('场景', '单轮预算', '方法', '有效控制步')] +
                     [fmt(r[k]) for k in ('末步ESS占比中位数%', '第0点回选占比%', '保命或增广触发控制步占比%')] for r in inner])
    report += ['## 图中同种子对照']
    report += table(['候选场景', 'N', '种子', '方法', '结局', '最终末端误差 mm'],
                    [[r[k] for k in ('场景', '单轮预算', '种子', '方法', '结局')] +
                     [fmt(r['最终末端误差毫米'])] for r in selected])
    report += [f'[成功率与碰撞率](figures/{FIGURES[0]}) · [全身轨迹残影](figures/{FIGURES[1]})',
               '',
               f'[逐局记录]({EPISODES}) · [完整战绩](tables/screening_summary.csv) · [几何核验](tables/candidates_geometry_check.csv) · [配对与成功率差](tables/candidates_discrimination.csv)',
               '',
               '[2A 独立配置](configs/candidate_2A.yaml) · [2B 独立配置](configs/candidate_2B.yaml)']
    (output / 'screening_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    output = parser.parse_args().output
    geometry = require_geometry(output)
    rows = read_rows(output / EPISODES)
    assert len(rows) == 200 and {key(r) for r in rows} == roster(output)
    assert all((output / r['轨迹']).is_file() for r in rows)
    summary = read_rows(output / 'tables/screening_summary.csv')
    compare = read_rows(output / 'tables/candidates_discrimination.csv')
    assert len(summary) == 20 and len(compare) == 4 and all(r['局数'] == '10' for r in summary)
    paths = [output / 'figures' / f for f in FIGURES]
    with TemporaryDirectory(prefix='字体-', dir=output) as tmp:
        configure_font(Path(tmp))
        motion = successful_motion(output, rows)
        verified_paths = {r['轨迹'] for r in motion if r['三处标记均按顺序越台钻梁']}
        bars(summary, paths[0])
        selected = overlays(rows, output, paths[1], verified_paths)
    for path in paths:
        with Image.open(path) as image:
            assert image.format == 'PNG' and min(image.size) >= 1200 and all(abs(v - 300) < .1 for v in image.info['dpi'])
            image.verify()
    write_report(output, geometry, summary, compare, selected, motion)
    history(output)


if __name__ == '__main__':
    main()
