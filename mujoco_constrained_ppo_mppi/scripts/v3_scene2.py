"""沿用冻结控制器，只校准两板横向位置及横梁高度。"""
import argparse
import copy
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from ..envs.franka_v2 import DEFAULT_V2, FrankaV2, load_config
from ..planners import SWITCHING
from ..planners.v2_planner import V2Planner
from .common import RESULTS, require_cuda, write_csv, write_json
from .v2_geometry_check import rolling_witness, straight_ik
from .v2_runner import episode_row, run_episode

OUT = RESULTS / 'v3_low_budget_formal'
FROZEN = DEFAULT_V2.with_name('franka_v3_frozen.yaml')
V2_SHA = '8bad5d71cf15bfe585d125b1dca0e3dce5b9938799d70e010b7d9b9bebfda52c'


def source_config():
    assert hashlib.sha256(DEFAULT_V2.read_bytes()).hexdigest() == V2_SHA
    return load_config(DEFAULT_V2)


def scene_config(source, offsets, mode='translate'):
    config = copy.deepcopy(source)
    left, right, top = config['scenes'][1]['obstacles']
    for target, axis, sign, distance in zip((left, right, top), (0, 0, 2), (-1, 1, 1), offsets):
        trim = axis == 0 and mode == 'trim'
        movement = distance / (2000 if trim else 1000)
        target['center'][axis] = round(target['center'][axis] + sign * movement, 6)
        if trim:
            target['size'][axis] = round(target['size'][axis] - movement, 6)
            assert target['size'][axis] > 0
    return config


def adjustments(source, config):
    original, revised = source['scenes'][1], config['scenes'][1]
    a, b = boundaries(original), boundaries(revised)
    offsets = tuple(round(value * 1000, 3) for value in (a[0] - b[0], b[1] - a[1], b[4] - a[4]))
    trim = any(x['size'][0] != y['size'][0] for x, y in zip(original['obstacles'][:2], revised['obstacles'][:2]))
    return offsets, 'trim' if trim else 'translate'


def boundaries(scene):
    left, right, top = scene['obstacles']
    return (left['center'][0] + left['size'][0], right['center'][0] - right['size'][0],
            left['center'][1] - left['size'][1], left['center'][1] + left['size'][1],
            top['center'][2] - top['size'][2])


def assess_passage(task, record):
    """按完整轨迹的过板平面事件，区分穿缝、绕到墙外与越过横梁。"""
    xlo, xhi, ylo, yhi, zhi = boundaries(task.scene)
    site = np.asarray(record['site'])
    times = np.asarray(record['physical_time'])
    event = {}
    for name, plane in (('近沿', ylo), ('中面', (ylo + yhi) / 2), ('远沿', yhi)):
        for i in np.nonzero((site[:-1, 1] < plane) & (site[1:, 1] >= plane))[0]:
            position, after = site[i], site[i + 1]
            fraction = (plane - position[1]) / (after[1] - position[1])
            point = position + fraction * (after - position)
            if xlo <= point[0] <= xhi and point[2] < zhi:
                event[name] = [float(times[i] + fraction * (times[i + 1] - times[i])), float(point[0]), float(point[2])]
                break
    return event


def static_path(source):
    task = FrankaV2(source, 1)
    nodes = np.asarray([task.start, *task.scene['verification_waypoints'], task.goal_reference])
    route = np.concatenate([np.linspace(a, b, 501) for a, b in zip(nodes, nodes[1:])]).astype(np.float32)
    joint = np.linspace(task.start, task.goal_reference, 301)
    cartesian, residual = straight_ik(task, joint)
    _, points = jax.jit(task.sphere_positions)(route)
    return task, route, np.asarray(points), joint, cartesian, float(residual)


def box_path_gap(points, radii, shape):
    local = np.abs(points - np.asarray(shape['center'])) - shape['size']
    return np.min(np.linalg.norm(np.maximum(local, 0), axis=-1) + np.minimum(np.max(local, axis=-1), 0) - radii, axis=0)


def geometry(task, offsets, route, joint, cartesian, residual, reference_replay=False):
    xlo, xhi, ylo, yhi, zhi = boundaries(task.scene)
    _, clear = task._batch_geometry(route, jnp.zeros(len(route)))
    clearance = np.asarray(clear.block_until_ready())
    plan = float(clearance.min())
    rest, end = (task.pose(q)[1] for q in (task.start, task.goal_reference))
    q_min = min(task.pose(q)[1] for q in joint)
    x_min = min(task.pose(q)[1] for q in cartesian)
    if reference_replay:
        actual, step_count, reached = rolling_witness(task)
    else:
        actual, step_count, reached = '', '', ''
    result = {'场景': task.scene['name'], '左板外移毫米': offsets[0], '右板外移毫米': offsets[1], '横梁抬高毫米': offsets[2],
              '双板内沿间距毫米': (xhi - xlo) * 1000, '开口左沿米': xlo, '开口右沿米': xhi,
              '门近沿米': ylo, '门远沿米': yhi, '横梁下沿米': zhi,
              '起点原生净空毫米': rest * 1000, '目标原生净空毫米': end * 1000,
              '关节直线穿透深度毫米': -q_min * 1000, '末端直线穿透深度毫米': -x_min * 1000,
              '末端直线最大IK残差毫米': residual * 1000, '参考路径规划球串最小净空毫米': plan * 1000,
              '参考闭环真实网格最小净空毫米': actual * 1000 if reference_replay else '',
              '参考闭环控制步': step_count, '参考闭环达标': reached,
              '几何门槛通过': bool(min(rest, end) >= .060 and max(q_min, x_min) <= -.060 and .028 <= plan <= .045)}
    return result


def candidates(source, points, radii):
    # 每个箱体单独预计算参考路径净空，随后组合。板保持原纵深、厚度及高度。
    effects = []
    for i, high in enumerate((170, 70, 155)):
        values = {}
        for x in range(0, high + 1, 5):
            offset = [0, 0, 0]
            offset[i] = x
            obstacle = scene_config(source, offset)['scenes'][1]['obstacles'][i]
            values[x] = float(box_path_gap(points, radii, obstacle).min())
        effects.append(values)
    output = []
    for a, ma in effects[0].items():
        for b, mb in effects[1].items():
            for c, mc in effects[2].items():
                g = min(ma, mb, mc)
                if .02805 <= g <= .04495 and a + b <= 180:
                    output.append((a, b, c))
    return output


def choose_sequence(choices, phase):
    by_width = {}
    order = sorted(choices, key=lambda x: (x[0] + x[1], x[2], -x[0]))
    if phase == 'minimal':
        return order
    # 宽度从低到高抽取几何分配与横梁高度，保留亚候选避免只看一种分配。
    for left, right, top in order:
        width = left + right
        by_width.setdefault((width, left, right), []).append(top)
    grid = []
    for (width, left, right), tops in by_width.items():
        if width in (25, 35, 45, 55, 65, 75, 90, 105, 120, 135, 150, 165, 180):
            if right in (5, 10, 15, 20, 25, 35, 45, 55) or left in (20, 35, 55, 75, 95, 120, 145, 165):
                for top in sorted({tops[0], tops[len(tops) // 2], tops[-1]}):
                    grid.append((left, right, top))
    if phase == 'broad':
        early = [i for i in grid if i[1] in (5, 10, 15, 20, 25) and i[0] >= i[1]]
        # 目标在左侧。先按总宽的分位从左板主导的可行族均匀探测。
        families = {}
        for item in early:
            families.setdefault(item[0] + item[1], []).append(item)
        sequence = []
        for p in (.0, 1., .5, .25, .75):
            for family in families.values():
                sequence.append(family[round(p * (len(family) - 1))])
        return list(dict.fromkeys([*sequence, *grid, *order]))
    return grid


def replay_calibration(config, output, offsets, mode='translate', seeds=(0, 1)):
    task = FrankaV2(config, 1)
    planner = V2Planner(task, config['planner'], SWITCHING, 128)
    records = []
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for seed in seeds:
        outcome, raw = run_episode(task, planner, seed)
        label = {'translate': '移板', 'trim': '收内沿', 'diagnostic': '隔离诊断'}[mode]
        path = Path('calibration') / f'{label}-左{offsets[0]:g}-右{offsets[1]:g}-梁{offsets[2]:g}-种子{seed}.npz'
        row = episode_row(task, SWITCHING, 128, 128, seed, outcome, raw, path)
        gates = assess_passage(task, raw)
        qualified = outcome == '成功' and all(key in gates for key in ('近沿', '中面', '远沿'))
        ordered = qualified and gates['近沿'][0] <= gates['中面'][0] <= gates['远沿'][0]
        row.update({'左板外移毫米': offsets[0], '右板外移毫米': offsets[1], '横梁抬高毫米': offsets[2],
                    '几何调整方式': label,
                    '过板事件（时间秒，x米，z米）': repr(gates), '末端最大纵深米': float(np.asarray(raw['site'])[:, 1].max()),
                    '最接近目标毫米': float(np.linalg.norm(np.asarray(raw['site']) - raw['site_goal'], axis=1).min()) * 1000,
                    '闭环成功穿缝': bool(ordered)})
        records.append(row)
        results[seed] = (row, raw)
        print('校准', offsets, seed, outcome, f"末端误差 {row['最终末端误差毫米']:.2f} 毫米", gates, flush=True)
    return records, results


def validate_loaded(config, source):
    offsets, mode = adjustments(source, config)
    expected = scene_config(source, offsets, mode)
    expected['experiment'].update(seeds=list(range(10, 40)), budgets=[64, 128])
    assert config == expected and min(offsets) >= 0
    return offsets


def selected_artifacts(output, source, offsets, geometry_row, old, rows, raw, mode):
    config = scene_config(source, offsets, mode)
    config['experiment'].update(seeds=list(range(10, 40)), budgets=[64, 128])
    assert validate_loaded(config, source) == offsets
    if FROZEN.exists():
        assert load_config(FROZEN) == config
    else:
        staging = FROZEN.with_suffix('.yaml.tmp')
        staging.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
        staging.replace(FROZEN)
    digest = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    for row, replay in raw.values():
        np.savez_compressed(output / row['轨迹'], **replay)
    geometry_row.update({'配置 SHA-256': digest})
    old.update({'配置 SHA-256': V2_SHA})
    fields = ['版本', *dict.fromkeys([*old, *geometry_row])]
    write_csv(output / 'tables' / 'v3_scene2_geometry_audit.csv',
              [{'版本': label, **{k: record.get(k, '') for k in fields[1:]}}
               for label, record in (('原 270 mm', old), ('v3 冻结', geometry_row))])
    write_csv(output / 'calibration' / '冻结通过.csv', rows)
    write_json(output / '夹缝冻结验收.json', {'通过': True, 'v2 配置 SHA-256': V2_SHA, 'v3 配置 SHA-256': digest,
                                             '改动毫米': offsets, '调整方式': mode, '校准种子': [0, 1], '单轮预算': 128,
                                             '旧几何': old, '新几何': geometry_row})
    print('冻结', offsets, digest, flush=True)


def probe_sequence(mode):
    base = [(160, 20), (170, 10), (155, 25), (100, 5), (70, 35), (115, 25),
            (190, 5), (205, 5), (220, 0), (190, 20), (170, 25), (140, 45),
            (160, 45), (185, 45), (200, 45), (160, 55)]
    roofs = (190, 230, 260, 300, 130, 170) if mode == 'translate' else (155, 190, 230, 100)
    return [(a, b, c) for c in roofs for a, b in base]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--search-limit', type=int, default=60)
    parser.add_argument('--phase', choices=('broad','minimal','variant','roof','inner-edges','isolation','width','spread','limits'), default='broad')
    parser.add_argument('--try-offsets', type=float, nargs=3)
    parser.add_argument('--verify-only', action='store_true')
    options = parser.parse_args()
    require_cuda()
    output = options.output
    tables = output / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    source = source_config()
    base, route, points, joint, cartesian, residual = static_path(source)
    inputs = route, joint, cartesian, residual
    old = geometry(base, (0,0,0), *inputs, reference_replay=True)
    print('旧场景', old, flush=True)
    if not FROZEN.exists():
        write_csv(tables / 'v3_scene2_geometry_audit.csv', [{'版本': '原 270 mm', **old, '配置 SHA-256': V2_SHA}])
    mode = 'trim' if options.phase == 'inner-edges' else 'translate'
    if options.verify_only:
        frozen = load_config(FROZEN)
        offsets = validate_loaded(frozen, source)
        _, mode = adjustments(source, frozen)
        sequence = [offsets]
    elif options.try_offsets:
        sequence = [tuple(options.try_offsets)]
    elif options.phase == 'isolation':
        sequence = [(0, 0, 0), (1000, 1000, 1000), (1000, 20, 230), (160, 1000, 230), (160, 20, 1000)]
    elif options.phase == 'limits':
        sequence = [(210, 10, 1000), (210, 25, 1000), (214, 10, 1000), (214, 25, 1000),
                    (220, 10, 230), (240, 10, 230), (280, 10, 230), (310, 10, 230),
                    (350, 10, 230), (400, 10, 230)]
    elif options.phase in ('roof', 'inner-edges'):
        sequence = probe_sequence(mode)
    elif options.phase == 'width':
        sequence = [(a, b, c) for a in (195, 210, 225, 240, 255, 270, 290, 310)
                    for b in (5, 15, 25) for c in (155, 55, 95, 215)]
    elif options.phase == 'spread':
        generator = np.random.default_rng(29)
        near_left = [(int(a), int(b), int(c)) for a, b, c in generator.integers(
            [170, 6, 140], [215, 50, 282], size=(42, 3))]
        more_right = [(int(a), int(b), int(c)) for a, b, c in generator.integers(
            [92, 30, 20], [211, 77, 275], size=(57, 3))]
        sequence = [item for pair in zip(near_left, more_right) for item in pair] + more_right[len(near_left):]
    else:
        sequence = choose_sequence(candidates(source, points, base.spheres.radii), options.phase)
    calibration = []
    geometries = []
    for offset in sequence[:options.search_limit]:
        config = scene_config(source, offset, mode)
        if options.phase in ('isolation', 'limits'):
            if options.phase == 'limits':
                trial_task = FrankaV2(config, 1)
                geometries.append(geometry(trial_task, offset, *inputs))
            estimates, raw = replay_calibration(config, output / 'calibration', offset, 'diagnostic')
            for item, trace in raw.values():
                np.savez_compressed(output / item['轨迹'], **trace)
            calibration.extend(estimates)
            write_csv(output / 'calibration' / f'搜索-{options.phase}.csv', calibration)
            continue
        if options.phase in ('roof', 'inner-edges', 'width', 'spread'):
            obstacles = config['scenes'][1]['obstacles']
            estimated = min(box_path_gap(points, base.spheres.radii, shape).min() for shape in obstacles)
            if not .028 <= estimated <= .045:
                continue
        task = FrankaV2(config, 1)
        row = geometry(task, offset, *inputs)
        row['几何调整方式'] = '收内沿' if mode == 'trim' else '移板'
        geometries.append(row)
        if row['几何门槛通过']:
            estimates, raw = replay_calibration(config, output / 'calibration', offset, mode)
            passed = all(r['闭环成功穿缝'] for r in estimates)
            calibration.extend({**r, '轨迹': r['轨迹'] if passed else ''} for r in estimates)
            write_csv(output / 'calibration' / f'搜索-{options.phase}.csv', calibration)
            if passed:
                row = geometry(task, offset, *inputs, reference_replay=True)
                assert row['参考闭环达标'] and row['参考闭环真实网格最小净空毫米'] > 0
                write_csv(output / 'calibration' / f'几何-{options.phase}.csv', geometries)
                selected_artifacts(output, source, offset, row, old, estimates, raw, mode)
                return
        print('候选几何', offset, rounded(row), flush=True)
    if geometries:
        write_csv(output / 'calibration' / f'几何-{options.phase}.csv', geometries)
    if options.phase in ('isolation', 'limits'):
        return
    print('当前候选未同时通过硬几何与两种子闭环穿缝验收。', flush=True)
    raise SystemExit(4)


def rounded(row):
    return {k: round(row[k], 3) for k in ('目标原生净空毫米','关节直线穿透深度毫米','末端直线穿透深度毫米','参考路径规划球串最小净空毫米')}


if __name__ == '__main__':
    main()
