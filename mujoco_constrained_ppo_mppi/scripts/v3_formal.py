"""v3 矩阵、同步测速、同种子胜负及历史完整性验收。"""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from ..envs.franka_v2 import FrankaV2, load_config
from ..planners import ANNEALED, METHODS, SWITCHING
from ..planners.v2_planner import V2Planner
from .common import require_cuda, write_csv, write_json
from .v2_runner import read_rows, run_matrix
from .v2_speed import measure
from .v2_summary import grouped
from .v3_scene2 import FROZEN, OUT, source_config, validate_loaded

PROJECT = FROZEN.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_files():
    groups = [PROJECT / 'results/audit_pilot', PROJECT / 'results/v2_budget_sweep',
              PROJECT / 'planners', PROJECT / 'envs', PROJECT / 'geometry']
    all_files = [path for group in groups for path in group.rglob('*') if path.is_file() and '__pycache__' not in path.parts]
    all_files.append(PROJECT / 'configs/franka_v2_frozen.yaml')
    return {str(path.relative_to(PROJECT)): sha(path) for path in sorted(all_files)}


def lock_history(output):
    path = output / '历史与控制器SHA256.json'
    actual = protected_files()
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8')) == actual, '历史归档或冻结控制器哈希发生变化'
    else:
        write_json(path, actual)
    return len(actual)


def frozen_run(output):
    c = load_config(FROZEN)
    validate_loaded(c, source_config())
    confirmed = json.loads((output / '夹缝冻结验收.json').read_text(encoding='utf-8'))
    assert confirmed['通过'] and confirmed['v3 配置 SHA-256'] == sha(FROZEN)
    assert confirmed['旧几何']['参考路径规划球串最小净空毫米'] > 0
    g = confirmed['新几何']
    assert min(g['起点原生净空毫米'], g['目标原生净空毫米']) >= 60
    assert min(g['关节直线穿透深度毫米'], g['末端直线穿透深度毫米']) >= 60
    assert 28 <= g['参考路径规划球串最小净空毫米'] <= 45
    calibration = read_rows(output / 'calibration/冻结通过.csv')
    assert len(calibration) == 2 and {int(row['种子']) for row in calibration} == {0, 1}
    assert all(row['闭环成功穿缝'] == 'True' and row['结局'] == '成功' for row in calibration)
    return c


def run(output):
    devices = require_cuda()
    c = frozen_run(output)
    old_count = lock_history(output)
    target = output / '运行冻结配置.yaml'
    if target.exists():
        assert target.read_bytes() == FROZEN.read_bytes()
    else:
        target.write_bytes(FROZEN.read_bytes())
    settings = c['experiment']
    seeds, budgets = settings['seeds'], settings['budgets']
    rows = run_matrix(c, output, seeds, budgets, tuple(range(3)), METHODS)
    roster = [s['name'] for s in c['scenes']]
    assert len(rows) == 900 and {(r['场景'], r['方法'], int(r['单轮预算']), int(r['种子'])) for r in rows} == set(product(roster, METHODS, budgets, seeds))
    write_json(output / 'manifest.json', {'局数': 900, '场景': roster, '方法': list(METHODS), '种子': seeds, '预算': budgets,
                                        '设备': list(map(repr, devices)), '配置 SHA-256': sha(FROZEN), '历史及控制器完整性文件数': old_count})


def speed(output):
    device = require_cuda()[0]
    c = frozen_run(output)
    rows = []
    for index, scene in enumerate(c['scenes']):
        task = FrankaV2(c, index)
        state = jax.device_put(task.reset(0))
        key = jax.random.key(0)
        for budget in c['experiment']['budgets']:
            for i, method in enumerate(METHODS):
                planner = V2Planner(task, c['planner'], method, budget)
                mean = planner.initial_mean(state)
                if i == 0:
                    knots, _ = planner.sample(mean, key, 1.)
                    q = jax.jit(task._servo)(state[:2], planner.spline.decode(knots))[0][:, :, -1]
                    tick = state[2] + (1 + jnp.arange(q.shape[1], dtype=q.dtype)) * task.dt
                    fn = jax.jit(task.geometry)
                g50, g90 = measure(lambda: fn(q, tick))
                p50, p90 = measure(lambda: planner.plan(state, mean, key))
                rows.append({'场景': scene['name'], '方法': method, '单轮预算': budget, '总前向数': planner.total_rollouts,
                             '纯几何单批P50毫秒': g50, '纯几何单批P90毫秒': g90, '完整规划P50毫秒': p50,
                             '完整规划P90毫秒': p90, '预热次数': 4, '同步样本数': 17, '设备': repr(device)})
        jax.clear_caches()
    assert len(rows) == 30
    write_csv(output / 'tables' / 'v3_gpu_sync_speed.csv', rows)


def paired(rows, budgets, roster):
    ranking = {'成功': 2, '超时': 1, '碰撞': 0}
    index = {(r['场景'], int(r['单轮预算']), int(r['种子']), r['方法']): r['结局'] for r in rows}
    summary, detail = [], []
    for n in budgets:
        for method in METHODS:
            if method == SWITCHING:
                continue
            counter = Counter()
            for scene, seed in product(roster, range(10, 40)):
                a, b = index[scene, n, seed, SWITCHING], index[scene, n, seed, method]
                outcome = '胜' if ranking[a] > ranking[b] else '负' if ranking[a] < ranking[b] else '平'
                counter[outcome] += 1
                detail.append({'单轮预算': n, '场景': scene, '种子': seed, '本方方法': SWITCHING, '对照方法': method,
                               '本方结局': a, '对照结局': b, '配对结果': outcome})
            assert sum(counter.values()) == 90
            summary.append({'单轮预算': n, '本方方法': SWITCHING, '对照方法': method, '配对局数': 90,
                            **{field + '局': counter[field] for field in ('胜', '平', '负')},
                            **{field + '率%': counter[field] / 90 * 100 for field in ('胜', '平', '负')}})
    return summary, detail


def summarize(output):
    c = frozen_run(output)
    rows = read_rows(output / 'episodes.csv')
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    assert len(rows) == manifest['局数'] == 900 and manifest['配置 SHA-256'] == sha(FROZEN)
    whole, dw = grouped(rows, output, False)
    scenes, ds = grouped(rows, output, True)
    for group, length, count in ((whole, 10, 90), (scenes, 30, 30)):
        assert len(group) == length and all(r['局数'] == count for r in group)
        for row in group:
            initial = [float(r['初始真实净空毫米']) for r in rows if r['方法'] == row['方法'] and int(r['单轮预算']) == row['单轮预算']
                       and (row['场景'] == '三场景合计' or r['场景'] == row['场景'])]
            row['初始全身净空最小毫米'] = min(initial)
            row['初始全身净空中位毫米'] = float(np.median(initial))
    summary, detail = paired(rows, c['experiment']['budgets'], manifest['场景'])
    for name, values in [('v3_summary_90ep', whole), ('v3_by_scenario', scenes), ('v3_paired_win_loss', summary),
                         ('v3_paired_win_loss_by_seed', detail), ('v3_inner_diagnostics', dw + ds)]:
        write_csv(output / 'tables' / f'{name}.csv', values)
    assert lock_history(output) == manifest['历史及控制器完整性文件数']


def verify(output):
    from PIL import Image

    c = frozen_run(output)
    rows = read_rows(output / 'episodes.csv')
    expected = set(product((s['name'] for s in c['scenes']), METHODS, (64, 128), range(10, 40)))
    keys = {(r['场景'], r['方法'], int(r['单轮预算']), int(r['种子'])) for r in rows}
    assert keys == expected and len(rows) == len(expected) == 900
    for row in rows:
        assert (output / row['轨迹']).is_file()
        assert int(row['每步总前向数']) == int(row['单轮预算']) * (3 if row['方法'] == ANNEALED else 1)
    files = {'v3_summary_90ep': 10, 'v3_by_scenario': 30, 'v3_paired_win_loss': 8,
             'v3_inner_diagnostics': 16, 'v3_scene2_geometry_audit': 2, 'v3_gpu_sync_speed': 30}
    for name, length in files.items():
        assert len(read_rows(output / 'tables' / f'{name}.csv')) == length
    for row in read_rows(output / 'tables/v3_gpu_sync_speed.csv'):
        assert (row['预热次数'], row['同步样本数']) == ('4', '17')
    for name in ('fig1_v3_low_budget_overview', 'fig2_v3_franka_overlays_3scenes', 'fig3_v3_inner_diagnostics'):
        with Image.open(output / 'figures' / f'{name}.png') as image:
            assert image.format == 'PNG' and min(image.size) >= 1200
            assert all(abs(dpi - 300) < .1 for dpi in image.info['dpi'])
            image.verify()
    for index in (1, 2, 3):
        clip = output / 'videos' / f'场景{index}-执行对比.mp4'
        metadata = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                            '-show_entries', 'stream=codec_name,duration,nb_frames',
                                            '-of', 'json', str(clip)])
        stream, = json.loads(metadata)['streams']
        assert stream['codec_name'] == 'h264' and int(stream['nb_frames']) > 1 and float(stream['duration']) > 0
    assert (output / 'v3_low_budget_report.md').stat().st_size > 0
    assert (output / 'run_v3_low_budget.sh').resolve() == PROJECT / 'run_v3_low_budget.sh'
    print(f'已核验 900 局、6 份统计表、3 张 300 DPI PNG、3 段视频及 {lock_history(output)} 个历史文件。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('snapshot', 'speed', 'run', 'summary', 'verify'))
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'tables').mkdir(exist_ok=True)
    {'snapshot': lock_history, 'speed': speed, 'run': run, 'summary': summarize, 'verify': verify}[args.step](args.output)


if __name__ == '__main__':
    main()
