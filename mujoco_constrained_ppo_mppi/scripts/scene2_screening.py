"""独立候选场景的几何核验与 200 局低预算筛选。"""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import yaml

from ..envs.franka_v2 import FrankaV2
from ..planners import ANNEALED, METHODS, ORDINARY, STATIC, SWITCHING
from ..planners.v2_planner import V2Planner
from .common import RESULTS, require_cuda, write_csv, write_json
from .v2_geometry_check import straight_ik
from .v2_runner import episode_row, read_rows, run_episode
from .v2_summary import grouped
from .v3_scene2 import V2_SHA, source_config

OUT = RESULTS / 'scene2_candidate_screening'
CANDIDATES = ('2A', '2B')
BUDGETS = (64, 128)
SEEDS = tuple(range(10))
GEOMETRY = Path('tables/candidates_geometry_check.csv')
EPISODES = 'episodes_screening.csv'
PROJECT = RESULTS.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_path(output, candidate):
    return output / 'configs' / f'candidate_{candidate}.yaml'


def experiment(output, candidate):
    config = source_config()
    scene = yaml.safe_load(candidate_path(output, candidate).read_text(encoding='utf-8'))
    assert scene['name'].startswith(candidate + ' ')
    config['scenes'][1] = scene
    config['experiment'].update(seeds=list(SEEDS), budgets=list(BUDGETS))
    return config


def history(output):
    files = [PROJECT / 'configs/franka_v2_frozen.yaml']
    for group in ('results/v2_budget_sweep', 'results/v3_low_budget_formal', 'envs', 'geometry', 'planners', 'assets'):
        files.extend(p for p in (PROJECT / group).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    hashes = {str(path.relative_to(PROJECT)): sha(path) for path in sorted(files)}
    manifest = output / '历史与控制器SHA256.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8')) == hashes, '冻结源码或历史归档 SHA-256 发生变化'
    else:
        write_json(manifest, hashes)
    return len(hashes)


def native_witness(task, nodes):
    task.reset(0)
    clear = [task.native_clearance()]
    positions = [task.data.qpos.copy()]
    times = [0.]
    consecutive = 0
    arrival = 0
    collided = False
    segments = task.scene['reference_segment_steps']
    assert len(segments) == len(nodes) - 1 and all(s > 0 for s in segments)
    commands = []
    for start, end, steps in zip(nodes, nodes[1:], segments):
        x = np.arange(1, steps + 1) / steps
        blend = x * x * (3 - 2 * x)
        commands.extend(start + blend[:, None] * (end - start))
    assert len(commands) <= 100
    commands.extend([nodes[-1]] * (100 - len(commands)))
    for step, command in enumerate(commands, 1):
        result = task.step_true(command)
        _, _, time = result.state
        clear.append(result.clearance)
        times.append(float(time))
        positions.append(task.data.qpos.copy())
        if result.contact:
            collided = True
            break
        consecutive = consecutive + 1 if result.success else 0
        if consecutive == task.config['experiment']['goal_hold_steps'] and not arrival:
            arrival = step
    q = np.asarray(positions)
    site = np.asarray(jax.jit(task.sphere_positions)(q.astype(np.float32))[0])
    body = np.asarray(jax.jit(task.fk)(q.astype(np.float32))[0])
    return {'qpos': q, 'site': site, 'body': body, 'physical_time': np.asarray(times), 'clearance': np.asarray(clear),
            '到达步数': arrival, '碰撞': collided}


def crossing(positions, axis, plane, condition):
    for i in np.flatnonzero((positions[:-1, axis] < plane) & (positions[1:, axis] >= plane)):
        a, b = positions[i:i + 2]
        blend = (plane - a[axis]) / (b[axis] - a[axis])
        x = a + blend * (b - a)
        if condition(x):
            return int(i + 1), x
    return 0, np.full(3, np.nan)


def witness_maneuvers(candidate, scene, witness):
    site, body = witness['site'], witness['body']
    samples = {}
    if candidate == '2A':
        left, right, post = scene['obstacles']
        entrance = left['center'][0] - left['size'][0]
        ylo = left['center'][1] + left['size'][1]
        yhi = right['center'][1] - right['size'][1]
        center = (ylo + yhi) / 2
        def within_gap(x):
            return ylo < x[1] < yhi
        for label, track in (('末端', site), ('前臂', body[:, 5]), ('腕部', body[:, 7])):
            step, xyz = crossing(track, 0, entrance, within_gap)
            samples[f'{label}入廊步'] = step
            samples[f'{label}入廊坐标米'] = xyz.tolist() if step else []
        # 柱的纵向位置处，末端从靠底座一侧绕过圆柱。
        side, _ = crossing(site, 1, post['center'][1],
                          lambda x: x[0] < post['center'][0] - post['size'][0])
        samples['末端侧绕柱步'] = side
        samples['通道净宽毫米'] = (yhi - ylo) * 1000
        samples['目标横向偏心毫米'] = float(abs(center - site[-1, 1]) * 1000)
        valid = (side > 0 and 310 <= samples['通道净宽毫米'] <= 350.001
                 and all(samples[label + '入廊步'] > side for label in ('末端', '前臂', '腕部')))
    else:
        wall, roof = scene['obstacles'][:2]
        wall_top = wall['center'][2] + wall['size'][2]
        roof_bottom = roof['center'][2] - roof['size'][2]
        samples['挡台上沿米'], samples['横梁下沿米'] = wall_top, roof_bottom
        for label, track in (('末端', site), ('前臂', body[:, 5]), ('腕部', body[:, 7])):
            a, high = crossing(track, 1, wall['center'][1],
                               lambda x: abs(x[0] - wall['center'][0]) < wall['size'][0] and x[2] > wall_top)
            b, low = crossing(track, 1, roof['center'][1],
                              lambda x: abs(x[0] - roof['center'][0]) < roof['size'][0] and x[2] < roof_bottom)
            samples.update({f'{label}越台步': a, f'{label}钻梁步': b,
                            f'{label}越台高度米': float(high[2]) if a else '',
                            f'{label}钻梁高度米': float(low[2]) if b else ''})
        valid = all(0 < samples[label + '越台步'] < samples[label + '钻梁步'] for label in ('末端', '前臂', '腕部'))
    return bool(valid), samples


def straight_penetration(task, path):
    obstacles = task.external_ids[1:]
    robots = [geom for link in task.mesh_ids for geom in link]
    pairs = list(product(robots, obstacles))
    signed, index, arm, obstacle = 0., -1, '', ''
    for i, q in enumerate(path):
        task.data.qpos[:] = q
        mujoco.mj_kinematics(task.model, task.data)
        for robot_id, obstacle_id in pairs:
            gap = mujoco.mj_geomDistance(task.model, task.data, robot_id, obstacle_id, .01, None)
            if gap < signed:
                signed, index = gap, i
                arm = task.model.geom(robot_id).name
                obstacle = task.model.geom(obstacle_id).name
    return -signed, {'采样点': index, '机器人网格': arm, '障碍几何': obstacle}


def audit(output, candidate):
    task = FrankaV2(experiment(output, candidate), 1)
    scene = task.scene
    nodes = np.asarray([task.start, *scene['verification_waypoints'], task.goal_reference])
    start_site, start_gap = task.pose(task.start)
    goal_site, goal_gap = task.pose(task.goal_reference)
    distance = float(np.linalg.norm(goal_site - start_site))
    lower, upper = task.model.jnt_range.T
    reference = np.concatenate([np.linspace(a, b, 501) for a, b in zip(nodes, nodes[1:])]).astype(np.float32)
    _, sphere_gap = task._batch_geometry(reference, jnp.zeros(len(reference)))
    sphere_min = float(sphere_gap.min())
    joint = np.linspace(task.start, task.goal_reference, 301)
    cart, residual = straight_ik(task, joint)
    limits = bool(all((q >= lower).all() and (q <= upper).all() for q in (nodes, cart)))
    joint_depth, joint_pair = straight_penetration(task, joint)
    cart_depth, cart_pair = straight_penetration(task, cart)
    witness = native_witness(task, nodes)
    native = float(witness['clearance'].min())
    maneuver, events = witness_maneuvers(candidate, scene, witness)
    events.update({'关节直线最深接触对': joint_pair, '末端直线最深接触对': cart_pair})
    events_path = output / 'reference' / f'{candidate}-动作核验.json'
    write_json(events_path, events)
    np.savez_compressed(events_path.with_name(f'{candidate}-原生参考闭环.npz'), **witness)
    arrival = witness['到达步数']
    match = float(np.linalg.norm(goal_site - task.goal_site))
    passed = (limits and match < 1e-5 and .75 <= distance <= .98 and min(start_gap, goal_gap, joint_depth, cart_depth) >= .060
              and residual < .001 and sphere_min >= .030 and native >= .035 and 0 < arrival <= 100
              and not witness['碰撞'] and maneuver)
    return {'候选': candidate, '场景': scene['name'], '候选配置 SHA-256': sha(candidate_path(output, candidate)),
            '关节限位通过': limits, '起点净空毫米': start_gap * 1000, '目标净空毫米': goal_gap * 1000,
            '末端弦长米': distance, '目标参考IK误差毫米': match * 1000, '末端直线最大IK残差毫米': residual * 1000,
            '关节直线穿透毫米': joint_depth * 1000, '末端直线穿透毫米': cart_depth * 1000,
            '关节直线最深穿透障碍': joint_pair['障碍几何'], '末端直线最深穿透障碍': cart_pair['障碍几何'],
            '参考球串净空毫米': sphere_min * 1000, '参考原生闭环净空毫米': native * 1000,
            '参考闭环到达步数': arrival, '参考闭环程序步数': len(witness['physical_time']) - 1,
            '无大臂死卡与动作核验': maneuver, '参考动作事件': str(events_path.relative_to(output)),
            '通道净宽毫米': events.get('通道净宽毫米', ''), '挡台上沿米': events.get('挡台上沿米', ''),
            '横梁下沿米': events.get('横梁下沿米', ''), '五项通过': bool(passed)}


def run_audit(output):
    rows = [audit(output, candidate) for candidate in CANDIDATES]
    write_csv(output / GEOMETRY, rows)
    for row in rows:
        print(row, flush=True)
    if not all(r['五项通过'] for r in rows):
        raise SystemExit('两套场景均须通过五项几何门槛。')


def require_geometry(output):
    rows = read_rows(output / GEOMETRY)
    assert tuple(r['候选'] for r in rows) == CANDIDATES
    for row in rows:
        f = lambda i: float(row[i])
        assert row['候选配置 SHA-256'] == sha(candidate_path(output, row['候选']))
        assert row['五项通过'] == row['无大臂死卡与动作核验'] == row['关节限位通过'] == 'True'
        assert .75 <= f('末端弦长米') <= .98 and 1 <= f('参考闭环到达步数') <= 100
        assert all(f(k) >= 60 for k in ('起点净空毫米', '目标净空毫米', '关节直线穿透毫米', '末端直线穿透毫米'))
        assert f('参考球串净空毫米') >= 30 and f('参考原生闭环净空毫米') >= 35
    return rows


def roster(output):
    scenes = {experiment(output, candidate)['scenes'][1]['name'] for candidate in CANDIDATES}
    return set(product(scenes, BUDGETS, METHODS, SEEDS))


def key(row):
    return row['场景'], int(row['单轮预算']), row['方法'], int(row['种子'])


def run(output):
    geometry = require_geometry(output)
    history_count = history(output)
    device = require_cuda()[0]
    destination = output / EPISODES
    rows = read_rows(destination) if destination.exists() else []
    checksums = {r['候选']: r['候选配置 SHA-256'] for r in geometry}
    assert all(r['候选配置 SHA-256'] == checksums[r['候选']] for r in rows), '旧轨迹与候选几何 SHA-256 不一致'
    existing = {key(row) for row in rows}
    expected = roster(output)
    assert len(existing) == len(rows) and existing <= expected
    for candidate in CANDIDATES:
        config = experiment(output, candidate)
        task = FrankaV2(config, 1)
        scene = task.scene['name']
        for n, method in product(BUDGETS, METHODS):
            pending = [seed for seed in SEEDS if (scene, n, method, seed) not in existing]
            if not pending:
                continue
            planner = V2Planner(task, config['planner'], method, n)
            assert planner.total_rollouts == (3 if method == ANNEALED else 1) * n
            for seed in pending:
                outcome, trace = run_episode(task, planner, seed)
                archive = Path('trajectories') / f'{candidate}-预算{n}-方法{METHODS.index(method) + 1}-种子{seed}.npz'
                np.savez_compressed(output / archive, **trace)
                row = episode_row(task, method, n, planner.total_rollouts, seed, outcome, trace, archive)
                rows.append({'候选': candidate, '候选配置 SHA-256': checksums[candidate], **row})
                temporary = destination.with_suffix('.csv.tmp')
                write_csv(temporary, rows)
                temporary.replace(destination)
                print(f"{len(rows)} · {scene} · {method} · N={n} · 种子 {seed} · {outcome} · {row['控制步']} 步 · "
                      f"末端误差 {row['最终末端误差毫米']:.1f} mm", flush=True)
        jax.clear_caches()
    assert len(rows) == 200 and {key(r) for r in rows} == expected
    write_json(output / 'manifest.json', {'局数': len(rows), '设计种子': list(SEEDS), '预算': list(BUDGETS),
                                        '方法': list(METHODS), '设备': repr(device), 'v2 SHA-256': V2_SHA,
                                        '已核验历史与控制器文件数': history_count,
                                        '场景配置': {r['候选']: r['候选配置 SHA-256'] for r in geometry}})


def summarize(output):
    geometry = require_geometry(output)
    rows = read_rows(output / EPISODES)
    assert len(rows) == 200 and {key(r) for r in rows} == roster(output)
    checksums = {r['候选']: r['候选配置 SHA-256'] for r in geometry}
    assert all(r['候选配置 SHA-256'] == checksums[r['候选']] for r in rows)
    summary, inner = grouped(rows, output, True)
    assert len(summary) == 20 and all(r['局数'] == 10 for r in summary) and len(inner) == 8
    write_csv(output / 'tables/screening_summary.csv', summary)
    write_csv(output / 'tables/screening_inner_diagnostics.csv', inner)
    by_score = {(r['场景'], r['单轮预算'], r['方法']): r for r in summary}
    matched_outcomes = {key(r): r['结局'] for r in rows}
    rank = {'碰撞': 0, '超时': 1, '成功': 2}
    compare = []
    for geo, n in product(geometry, BUDGETS):
        scene = geo['场景']
        ours, standard, static, anneal = (by_score[scene, n, m] for m in (SWITCHING, ORDINARY, STATIC, ANNEALED))
        pair = Counter(int(np.sign(rank[matched_outcomes[scene, n, SWITCHING, s]] - rank[matched_outcomes[scene, n, ANNEALED, s]]))
                       for s in SEEDS)
        compare.append({'候选': geo['候选'], '场景': scene, '单轮预算': n, '方法': SWITCHING,
                        '成功局': ours['成功局'], '碰撞局': ours['碰撞局'], '成功率%': ours['成功率%'],
                        f'相对{ORDINARY}成功率差百分点': ours['成功率%'] - standard['成功率%'],
                        f'相对{STATIC}成功率差百分点': ours['成功率%'] - static['成功率%'],
                        f'相对{ANNEALED}成功率差百分点': ours['成功率%'] - anneal['成功率%'],
                        f'相对{ANNEALED}胜': pair[1], f'相对{ANNEALED}平': pair[0], f'相对{ANNEALED}负': pair[-1],
                        **{f'相对{ANNEALED} P{p}加速倍数': ours[f'相对{ANNEALED} P{p}加速倍数'] for p in (50, 90)}})
    write_csv(output / 'tables/candidates_discrimination.csv', compare)
    assert history(output) == json.loads((output / 'manifest.json').read_text(encoding='utf-8'))['已核验历史与控制器文件数']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('snapshot', 'geometry', 'run', 'summary'))
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    for folder in ('tables', 'trajectories', 'reference', 'figures'):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    {'snapshot': history, 'geometry': run_audit, 'run': run, 'summary': summarize}[args.step](args.output)


if __name__ == '__main__':
    main()
