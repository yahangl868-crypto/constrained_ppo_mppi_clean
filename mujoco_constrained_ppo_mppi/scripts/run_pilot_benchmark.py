"""以相同随机种子和冻结配置运行完整 Franka 先导评测矩阵。"""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from ..envs.franka_avoidance import DEFAULT_CONFIG, FrankaAvoidance, load_config
from ..planners import METHODS, Planner
from .common import RESULTS, require_cuda, write_csv, write_json


def run_episode(task, planner, seed):
    config = task.config['experiment']
    state = task.reset(seed)
    site, gap = task.geometry_batch(state[0])
    qpos, qvel, sites = [state[0]], [state[1]], [np.asarray(site)]
    clearance, commands, diagnostics, elapsed, loop_time = [float(gap)], [], [], [], []
    mean = planner.initial_mean(state)
    key = jax.random.key(seed)
    # 提前完成各形状的编译，闭环计时只记录同步后的热调用。
    jax.block_until_ready(planner.plan(state, mean, jax.random.fold_in(key, 0)))
    task.geometry_batch(np.tile(state[0], (task.substeps, 1)))[1].block_until_ready()
    result, stable = '超时', 0
    for i in range(config['max_steps']):
        before = perf_counter()
        action, mean, diagnostic = planner.plan(state, mean, jax.random.fold_in(key, i))
        applied = np.asarray(action)
        elapsed.append((perf_counter() - before) * 1000)
        transition = task.step_true(applied)
        loop_time.append((perf_counter() - before) * 1000)
        state = transition.state
        qpos.append(state[0])
        qvel.append(state[1])
        sites.append(task.data.site_xpos[task.site_id].copy())
        clearance.append(transition.clearance)
        commands.append(applied)
        diagnostics.append(np.asarray(diagnostic))
        if transition.contact:
            result = '碰撞'
            break
        stable = stable + 1 if transition.success else 0
        if stable >= config['goal_hold_steps']:
            result = '成功'
            break
    return result, dict(qpos=qpos, qvel=qvel, site=sites, clearance=clearance, action=commands,
                        diagnostic=diagnostics, plan_ms=elapsed, loop_ms=loop_time, dt=task.dt,
                        site_goal=task.goal_site, joint_goal=task.goal)


def aggregate(rows):
    summary = []
    keys = dict.fromkeys((row['场景'], row['方法']) for row in rows)
    for scene, method in keys:
        group = [row for row in rows if row['场景'] == scene and row['方法'] == method]
        successes = [row for row in group if row['结局'] == '成功']
        summary.append({'场景': scene, '方法': method, '局数': len(group), '成功': len(successes),
                        '碰撞': sum(row['结局'] == '碰撞' for row in group),
                        '超时': sum(row['结局'] == '超时' for row in group),
                        '成功率': len(successes) / len(group),
                        '到达时间中位数（秒）': round(float(np.median([row['时长（秒）'] for row in successes])), 4) if successes else '',
                        '单局最小净空中位数（毫米）': round(float(np.median([row['最小净空（毫米）'] for row in group])), 4),
                        '单局规划 P50 的中位数（毫秒）': round(float(np.median([row['规划 P50（毫秒）'] for row in group])), 4)})
    return summary


def report(path, summary, manifest, config, episodes):
    content = ['# Franka Panda 全身避障先导评测', '',
               f"每种方法每步共同使用 {config['planner']['budget']} 条候选，预测 {config['planner']['horizon']} 步。"
               f"真实控制周期 {config['physics']['timestep'] * config['physics']['substeps']:.3f} 秒。"
               '每局按首次碰撞、连续到达或步数上限结束。', '',
               f"配置 SHA-256 为 `{manifest['配置 SHA-256']}`。使用种子 {manifest['种子']}。", '',
               '| 场景 | 方法 | 成功 / 碰撞 / 超时 | 成功局到达时间中位数（秒） | 单局最小净空中位数（毫米） | 单局规划 P50 的中位数（毫秒） |',
               '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in summary:
        record = [row['成功'], row['碰撞'], row['超时']]
        content.append(f"| {row['场景']} | {row['方法']} | {' / '.join(map(str, record))} | "
                       f"{row['到达时间中位数（秒）'] or '—'} | {row['单局最小净空中位数（毫米）']:.2f} | "
                       f"{row['单局规划 P50 的中位数（毫秒）']:.2f} |")
    content += ['', '## 跨场景合计', '',
                '| 方法 | 成功 / 碰撞 / 超时 | 成功局到达时间中位数（秒） | 单局最小净空中位数（毫米） |',
                '| --- | ---: | ---: | ---: |']
    for method in METHODS:
        group = [row for row in episodes if row['方法'] == method]
        counts = ' / '.join(str(sum(row['结局'] == state for row in group)) for state in ('成功', '碰撞', '超时'))
        arrivals = [row['时长（秒）'] for row in group if row['结局'] == '成功']
        median = f'{np.median(arrivals):.2f}' if arrivals else '—'
        clearance = np.median([row['最小净空（毫米）'] for row in group])
        content.append(f'| {method} | {counts} | {median} | {clearance:.2f} |')
    content += ['', '可核对 [逐局数据](episodes.csv)、[分组统计](summary.csv)、[方法对比图](figures/方法对比.png) 和逐帧原始轨迹 `trajectories/`。']
    path.write_text('\n'.join(content) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, default=RESULTS / 'pilot')
    args = parser.parse_args()
    devices = require_cuda()
    config = load_config(args.config)
    output = args.output.resolve()
    (output / 'trajectories').mkdir(parents=True, exist_ok=True)
    (output / 'frozen_config.yaml').write_bytes(args.config.read_bytes())
    seeds = config['experiment']['seeds']
    rows = []
    for scene_index, scene in enumerate(config['scenes']):
        task = FrankaAvoidance(config, scene_index, config['experiment']['backend'])
        for method_index, method in enumerate(METHODS):
            planner = Planner(task, config['planner'], method)
            for seed in seeds:
                result, episode = run_episode(task, planner, seed)
                n = len(episode['action'])
                path = Path('trajectories') / f'{scene_index + 1}-{method_index + 1}-{seed}.npz'
                np.savez_compressed(output / path, **episode)
                row = {'场景': scene['name'], '方法': method, '种子': seed, '结局': result, '控制步数': n,
                       '每步候选预算': config['planner']['budget'], '时长（秒）': round(n * task.dt, 4),
                       '最小净空（毫米）': round(float(np.min(episode['clearance']) * 1000), 4),
                       '终点误差（毫米）': round(float(np.linalg.norm(episode['site'][-1] - task.goal_site) * 1000), 4),
                       '规划 P50（毫秒）': round(float(np.percentile(episode['plan_ms'], 50)), 4),
                       '规划 P95（毫秒）': round(float(np.percentile(episode['plan_ms'], 95)), 4),
                       '闭环 P50（毫秒）': round(float(np.percentile(episode['loop_ms'], 50)), 4),
                       '原始轨迹': path.as_posix()}
                rows.append(row)
                write_csv(output / 'episodes.csv', rows)
                print(f"{scene['name']} · {method} · 种子 {seed} · {result} · "
                      f"最小净空 {row['最小净空（毫米）']:.1f} 毫米 · {n} 步", flush=True)
        jax.clear_caches()
    summary = aggregate(rows)
    write_csv(output / 'summary.csv', summary)
    manifest = {'配置 SHA-256': hashlib.sha256(args.config.read_bytes()).hexdigest(), '局数': len(rows),
                '场景': [scene['name'] for scene in config['scenes']], '方法': list(METHODS), '种子': seeds,
                '设备': [repr(device) for device in devices], '预测后端': config['experiment']['backend'],
                '每步候选总数': config['planner']['budget'], '三轮各预算': [config['planner']['budget'] // 3] * 3}
    write_json(output / 'manifest.json', manifest)
    report(output / '先导评测报告.md', summary, manifest, config, rows)


if __name__ == '__main__':
    main()
