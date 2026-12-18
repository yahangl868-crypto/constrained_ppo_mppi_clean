"""切向权重扫描、冻结和低样本对照均只运行设计种子 0–9。"""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from ..envs.franka_v2 import FrankaV2, load_config
from ..planners import ANNEALED, METHODS, SWITCHING
from ..planners.switching_ppo_mppi import tangent_projection, tangential_ascent
from ..planners.v2_constraints import CONFLICT, COSINE_AFTER, COSINE_BEFORE, SAFETY_UPDATES, TANGENT_DIAGNOSTIC_START
from ..planners.v2_planner import V2Planner
from .common import RESULTS, require_cuda, write_csv, write_json
from .scene2_screening import sha
from .v2_runner import episode_row, read_rows, run_episode
from .v2_speed import measure
from .v2_summary import statistic
from .v3_scene2 import V2_SHA, source_config

OUT = RESULTS / 'v4_tangential_switching_eval'
SCREEN = RESULTS / 'scene2_candidate_screening'
SCENE_2 = SCREEN / 'configs/candidate_2B.yaml'
SCENE_2_SHA = '9bc5352d493321ab2341a77f2d6ee3e5a4dcd69570a8af80911cd64016633eb7'
CANDIDATE = RESULTS.parent / 'configs/franka_v4_candidate.yaml'
WEIGHTS = (0., .25, .45, .65, .85)
BUDGETS = (64, 128)
SEEDS = tuple(range(10))
ABLATION = SWITCHING + '（无切向投影消融）'
BASELINES = tuple(m for m in METHODS if m != SWITCHING)
SWEEP_FILE = 'episodes_sweep.csv'
BASELINES_FILE = 'episodes_baselines.csv'
WEIGHT = '切向权重'
ALLOWED_SOURCE = {'planners/switching_ppo_mppi.py', 'planners/v2_constraints.py', 'planners/v2_planner.py'}


def config(weight):
    base = source_config()
    assert sha(SCENE_2) == SCENE_2_SHA
    base['scenes'][1] = yaml.safe_load(SCENE_2.read_text(encoding='utf-8'))
    base['experiment'].update(seeds=list(SEEDS), budgets=list(BUDGETS), calibration_seeds=list(SEEDS))
    base['planner']['tangent_weight'] = float(weight)
    return base


def verify_history(output):
    initial = json.loads((output / 'logs/修改前SHA256.json').read_text(encoding='utf-8'))
    current = {}
    for name, old_hash in initial.items():
        current[name] = sha(RESULTS.parent / name)
        if name not in ALLOWED_SOURCE:
            assert current[name] == old_hash, f'冻结文件哈希变化 {name}'
    assert {name for name in current if current[name] != initial[name]} == ALLOWED_SOURCE
    write_json(output / 'logs/历史与源码完整性.json', {'原有文件数': len(initial), '哈希保持一致': len(initial) - len(ALLOWED_SOURCE),
                                                      'v2 配置 SHA-256': V2_SHA, '场景 2B SHA-256': SCENE_2_SHA,
                                                      '变动源码': {name: {'修改前': initial[name], '修改后': current[name]}
                                                                   for name in sorted(ALLOWED_SOURCE)}})


def norm_rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def math_checks():
    generator = np.random.default_rng(0)
    safety = norm_rows(generator.normal(size=(100, 35)))
    task = norm_rows(generator.normal(size=(100, 35)))
    task[64:74] -= np.sum(safety[64:74] * task[64:74], axis=1, keepdims=True) * safety[64:74]
    task[74:84] = 2 * safety[74:84]
    task[84:96] = -2 * safety[84:96]
    safety[96:98] = 0.
    task[98:] = 0.
    safe, tasks = jnp.float32(safety), jnp.float32(task)

    def directions(s, t, weight):
        with jax.default_matmul_precision('highest'):
            return jax.vmap(lambda gi, ti: tangential_ascent(gi, tangent_projection(ti, gi), weight))(s, t)

    apply = jax.jit(directions, static_argnums=2)
    reference = np.asarray(safe, dtype=np.float64)
    norm = np.linalg.norm(reference, axis=1)
    checked = []
    for weight in WEIGHTS:
        actual = np.asarray(apply(safe, tasks, weight), dtype=np.float64)
        dot = np.sum(actual * reference, axis=1)
        bound = 1. / np.sqrt(1. + weight**2)
        nonzero = norm > 1e-8
        cos = dot[nonzero] / (np.linalg.norm(actual[nonzero], axis=1) * norm[nonzero])
        assert (dot >= norm**2 - 1e-6).all() and (cos >= bound - 1e-6).all()
        assert np.array_equal(actual[96:], reference[96:])
        if weight == 0.:
            assert np.array_equal(actual, reference)
        checked.append({WEIGHT: weight, '样本数': len(safe), '非零安全梯度角度样本数': int(nonzero.sum()),
                        '内积减安全范数平方最小值': float((dot - norm**2).min()), '余弦最小值': float(cos.min()),
                        '余弦理论下界': float(bound), '断言通过': True})
    return {'向量维数': 35, '随机源': 0, '普通随机': 64, '正交': 10, '同向': 10, '反向': 12, '零向量': 4, '逐权重': checked}


def regression():
    backup_rows = read_rows(SCREEN / 'episodes_screening.csv')
    [episode] = [r for r in backup_rows if r['候选'] == '2B' and r['方法'] == SWITCHING
                 and r['单轮预算'] == '64' and r['种子'] == '0']
    assert episode['候选配置 SHA-256'] == SCENE_2_SHA
    archived = SCREEN / episode['轨迹']
    rows = []
    for collect in (False, True):
        current = config(0.)
        task = FrankaV2(current, 1)
        planner = V2Planner(task, current['planner'], SWITCHING, 64, collect_tangent=collect)
        outcome, trace = run_episode(task, planner, 0, replay_tangent=collect)
        assert outcome == episode['结局']
        with np.load(archived, allow_pickle=False) as previous:
            bits = {}
            for key in ('action', 'qpos', 'qvel', 'site', 'clearance', 'physical_time', 'site_goal', 'dt'):
                actual = np.asarray(trace[key])
                prior = previous[key]
                bits[key] = bool(actual.shape == prior.shape and actual.dtype == prior.dtype and actual.tobytes() == prior.tobytes())
            diagnostic = np.asarray(trace['diagnostic'])[:, :TANGENT_DIAGNOSTIC_START]
            old_diagnostic = previous['diagnostic']
            error = float(np.max(np.abs(diagnostic - old_diagnostic)))
            first = np.asarray(trace['action'][0])
            first_equal = first.tobytes() == previous['action'][0].tobytes()
            print('归档轨迹比较', collect, bits, '诊断最大差', error, flush=True)
            assert first_equal and all(bits.values()), (collect, bits)
            rows.append({'开启切向诊断': collect, '首动作逐位相同': first_equal, '首动作最大绝对误差': 0.,
                         '轨迹最大绝对误差': 0., '结局': outcome, '控制步': len(trace['action']), '逐数组比较': bits,
                         '既有诊断逐位相同': diagnostic.tobytes() == old_diagnostic.tobytes(), '既有诊断最大绝对误差': error})
    return {'场景': episode['场景'], '单轮预算': 64, '种子': 0, WEIGHT: 0.,
            '历史轨迹': str(archived.relative_to(RESULTS.parent)), '轨迹 SHA-256': sha(archived), '核验': rows}


def run_checks(output):
    device = require_cuda()[0]
    verify_history(output)
    checks = {'设备': repr(device), '数学性质': math_checks(), '零权重归档回归': regression(), '通过': True}
    write_json(output / 'logs/unit_checks.json', checks)
    print('投影性质与零权重逐位轨迹检查均通过', flush=True)


def tangent_stats(diagnostics):
    values = np.asarray(diagnostics)
    if values.shape[1] == TANGENT_DIAGNOSTIC_START:
        return {'安全分支迭代数': '', '冲突梯度占比%': '', '投影前余弦中位数': '', '投影后余弦中位数': '',
                '诊断回放分支次数差异控制步': ''}
    triplets = values[:, TANGENT_DIAGNOSTIC_START:].reshape(len(values), -1, 3)
    is_safe = np.isfinite(triplets[..., CONFLICT])
    triggered = triplets[is_safe]
    discrepancies = np.count_nonzero(is_safe.sum(axis=1) != values[:, SAFETY_UPDATES])

    def median_finite(column):
        valid = triggered[np.isfinite(triggered[:, column]), column]
        return float(np.median(valid)) if len(valid) else ''

    return {'安全分支迭代数': len(triggered), '冲突梯度占比%': float(100 * triggered[:, CONFLICT].mean()) if len(triggered) else '',
            '投影前余弦中位数': median_finite(COSINE_BEFORE), '投影后余弦中位数': median_finite(COSINE_AFTER),
            '诊断回放分支次数差异控制步': int(discrepancies)}


def episode_key(row):
    return row['场景'], int(row['单轮预算']), row['方法'], row[WEIGHT], int(row['种子'])


def participant(execution, weight):
    if execution == SWITCHING:
        return (ABLATION if weight == 0. else SWITCHING), f'{weight:.2f}'
    return execution, ''


def experiment_rows(output, sweep):
    assert json.loads((output / 'logs/unit_checks.json').read_text(encoding='utf-8'))['通过']
    require_cuda()
    destination = output / (SWEEP_FILE if sweep else BASELINES_FILE)
    rows = read_rows(destination) if destination.exists() else []
    completed = {episode_key(r) for r in rows}
    assert len(completed) == len(rows)
    roster = [(SWITCHING, w) for w in WEIGHTS] if sweep else [(m, 0.) for m in BASELINES]
    expected = {(scene['name'], n, *participant(method, weight), seed)
                for scene, n, (method, weight), seed in product(config(0.)['scenes'], BUDGETS, roster, SEEDS)}
    assert completed <= expected
    if not sweep:
        frozen_weight(output)
    for i in range(3):
        current = config(0.)
        task = FrankaV2(current, i)
        scene = task.scene['name']
        for n, (method, weight) in product(BUDGETS, roster):
            label, text_weight = participant(method, weight)
            pending = [seed for seed in SEEDS if (scene, n, label, text_weight, seed) not in completed]
            if not pending:
                continue
            planner_config = {**current['planner'], 'tangent_weight': weight}
            planner = V2Planner(task, planner_config, method, n, collect_tangent=sweep)
            assert planner.total_rollouts == (3 if method == ANNEALED else 1) * n
            for seed in pending:
                result, trace = run_episode(task, planner, seed, replay_tangent=sweep)
                group = f'权重{text_weight}' if sweep else f'基线{METHODS.index(method) + 1}'
                path = Path('trajectories') / f'场景{i + 1}-预算{n}-{group}-种子{seed}.npz'
                np.savez_compressed(output / path, **trace)
                row = episode_row(task, method, n, planner.total_rollouts, seed, result, trace, path)
                row['方法'] = label
                rows.append({**row, WEIGHT: text_weight, **tangent_stats(trace['diagnostic'])})
                temporary = destination.with_suffix('.csv.tmp')
                write_csv(temporary, rows)
                temporary.replace(destination)
                print(f"{len(rows)}/{len(expected)} · {scene} · {label} · N={n} · 权重 {text_weight or '—'} · 种子 {seed} · {result} · "
                      f"末端误差 {row['最终末端误差毫米']:.1f} mm", flush=True)
        jax.clear_caches()
    assert len(rows) == len(expected) and {episode_key(r) for r in rows} == expected
    return rows


def metrics(rows, output):
    normalized = [{**r, '方法': SWITCHING if r['方法'] == ABLATION else r['方法']} for r in rows]
    stats, inner = statistic(normalized, output)
    if rows[0][WEIGHT] != '':
        diagnostics = []
        for row in rows:
            with np.load(output / row['轨迹'], allow_pickle=False) as trajectory:
                diagnostics.extend(trajectory['diagnostic'])
        extra = tangent_stats(diagnostics)
    else:
        extra = {'安全分支迭代数': '', '冲突梯度占比%': '', '投影前余弦中位数': '', '投影后余弦中位数': '',
                 '诊断回放分支次数差异控制步': ''}
    return {**stats, **extra}, {**inner, **extra}


def sweep_tables(rows, output):
    data = defaultdict(list)
    for r in rows:
        w = float(r[WEIGHT])
        data[w, '三场景合计', 0].append(r)
        data[w, r['场景'], 0].append(r)
        data[w, r['场景'], int(r['单轮预算'])].append(r)
    summary = []
    for (w, scene, n), r in sorted(data.items()):
        summary.append({'场景': scene, '单轮预算': n or '两档合计', '方法': participant(SWITCHING, w)[0], WEIGHT: w,
                        **metrics(r, output)[0]})
    write_csv(output / 'tables/alpha_sweep_summary.csv', summary)
    assert len(summary) == 50
    return summary


def choose(summary, output):
    totals = [r for r in summary if r['场景'] == '三场景合计']
    assert len(totals) == 5 and all(r['局数'] == 60 for r in totals)

    def ranking(row):
        seconds = row['成功局到达时间中位数秒']
        return (row['碰撞局'], -row['成功局'], -row['执行后单局最小全身净空中位数毫米'],
                seconds if seconds != '' else np.inf, row[WEIGHT])

    placed = sorted(totals, key=ranking)
    winner = placed[0][WEIGHT]
    formal = config(winner)
    formal['experiment'].update(seeds=list(range(10, 40)))
    raw = yaml.safe_dump(formal, allow_unicode=True, sort_keys=False)
    if CANDIDATE.exists():
        assert load_config(CANDIDATE) == formal
    else:
        CANDIDATE.write_text(raw, encoding='utf-8')
    (output / CANDIDATE.name).write_bytes(CANDIDATE.read_bytes())
    write_json(output / 'logs/权重冻结.json', {WEIGHT: winner, '候选配置 SHA-256': sha(CANDIDATE),
                                           '排序': ['碰撞局数升序', '成功局数降序', '执行后最小净空中位数降序',
                                                    '成功局到达时间中位数升序', '权重升序'],
                                           '排序后的各档统计': placed})
    print(f'冻结切向权重 {winner:.2f} · 候选配置 SHA-256 {sha(CANDIDATE)}', flush=True)


def frozen_weight(output):
    marker = json.loads((output / 'logs/权重冻结.json').read_text(encoding='utf-8'))
    weight = marker[WEIGHT]
    expected = config(weight)
    expected['experiment'].update(seeds=list(range(10, 40)))
    assert weight in WEIGHTS and expected == load_config(CANDIDATE)
    assert marker['候选配置 SHA-256'] == sha(CANDIDATE)
    return weight


def sweep(output):
    choose(sweep_tables(experiment_rows(output, True), output), output)


def comparison(output):
    w = frozen_weight(output)
    weights = read_rows(output / SWEEP_FILE)
    baseline = read_rows(output / BASELINES_FILE)
    assert len(baseline) == 240 and len(weights) == 300
    zero = [r for r in weights if float(r[WEIGHT]) == 0.]
    chosen = [{**r, '方法': SWITCHING} for r in weights if float(r[WEIGHT]) == w]
    groups = defaultdict(list)
    for r in baseline + zero + chosen:
        groups[r['场景'], int(r['单轮预算']), r['方法']].append(r)
    records = []
    for (scene, n, label), rows in groups.items():
        records.append({'场景': scene, '单轮预算': n, '方法': label, WEIGHT: rows[0][WEIGHT],
                        '每步总前向数': int(rows[0]['每步总前向数']), **metrics(rows, output)[0]})
    assert len(records) == 36 and all(r['局数'] == 10 for r in records)
    annealed = {(r['场景'], r['单轮预算']): r for r in records if r['方法'] == ANNEALED}
    method_order = (*METHODS, ABLATION)
    scene_order = [s['name'] for s in config(0.)['scenes']]
    records.sort(key=lambda r: (scene_order.index(r['场景']), r['单轮预算'], method_order.index(r['方法'])))
    for row in records:
        reference = annealed[row['场景'], row['单轮预算']]
        for p in (50, 90):
            k = f'规划P{p}毫秒'
            row[f'相对{ANNEALED} P{p}加速倍数'] = reference[k] / row[k]
    write_csv(output / 'tables/six_way_comparison_design_seeds.csv', records)


def speed(output):
    weight = frozen_weight(output)
    device = require_cuda()[0]
    current = config(weight)
    rows = []
    for i, scene in enumerate(current['scenes']):
        task = FrankaV2(current, i)
        state = jax.device_put(task.reset(0))
        draw = jax.random.fold_in(jax.random.key(0), 0)
        for n in BUDGETS:
            batch = []
            for method, label, w in ((SWITCHING, ABLATION, 0.), (SWITCHING, SWITCHING, weight), (ANNEALED, ANNEALED, 0.)):
                p = V2Planner(task, {**current['planner'], 'tangent_weight': w}, method, n)
                mean = p.initial_mean(state)
                p50, p90 = measure(lambda: p.plan(state, mean, draw))
                batch.append({'场景': scene['name'], '单轮预算': n, '方法': label,
                              WEIGHT: w if method == SWITCHING else '', '每步总前向数': p.total_rollouts, '预热次数': 4,
                              '同步计时次数': 17, '同步规划P50毫秒': float(p50), '同步规划P90毫秒': float(p90), '设备': repr(device)})
            for row in batch:
                for percentile in (50, 90):
                    column = f'同步规划P{percentile}毫秒'
                    row[f'相对{ABLATION} P{percentile}增量毫秒'] = row[column] - batch[0][column]
                    row[f'相对{ANNEALED} 同步P{percentile}加速倍数'] = batch[2][column] / row[column]
            rows.extend(batch)
        jax.clear_caches()
    assert len(rows) == 18
    write_csv(output / 'tables/synchronous_gpu_timing.csv', rows)
    scan = read_rows(output / 'tables/alpha_sweep_summary.csv')
    six = read_rows(output / 'tables/six_way_comparison_design_seeds.csv')
    combined = []
    for kind, group in (('切向权重扫描', scan), ('末步诊断横向对照', six), ('独立同步 GPU 计时', rows)):
        for r in group:
            combined.append({'类别': kind, **r})
    keys = tuple(dict.fromkeys(k for r in combined for k in r))
    write_csv(output / 'tables/tangential_inner_diagnostics.csv', [{k: r.get(k, '') for k in keys} for r in combined])
    verify_history(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('checks', 'sweep', 'baselines', 'comparison', 'speed'))
    parser.add_argument('--output', type=Path, default=OUT)
    options = parser.parse_args()
    for section in ('logs', 'tables', 'trajectories', 'figures'):
        (options.output / section).mkdir(parents=True, exist_ok=True)
    {'checks': run_checks, 'sweep': sweep, 'baselines': lambda out: experiment_rows(out, False),
     'comparison': comparison, 'speed': speed}[options.step](options.output)


if __name__ == '__main__':
    main()
