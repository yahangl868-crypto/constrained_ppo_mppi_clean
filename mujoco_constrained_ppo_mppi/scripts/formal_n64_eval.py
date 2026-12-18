"""冻结 N=64 矩阵、同种子断点、逐步统计、选片与 GPU 计时。"""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
from io import BytesIO
from itertools import product
import json
import math
from pathlib import Path
import sqlite3
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binomtest
import yaml

from ..envs.franka_v2 import FrankaV2, load_config
from ..planners import ANNEALED, DUAL, ORDINARY, SWITCHING
from ..planners.three_ledger import adam, surrogate
from ..planners.v2_constraints import (ESS_LAST, SAFETY_UPDATES, SELECTED, TANGENT_DIAGNOSTIC_START,
                                      likelihood, normalized_ledgers)
from ..planners.v2_planner import V2Planner
from .common import ROOT, RESULTS, require_cuda, write_csv, write_json
from .scene2_screening import sha, witness_maneuvers
from .v2_runner import episode_row, run_episode
from .v4_tangential_eval import ABLATION, BASELINES, tangent_stats

OUT = RESULTS / 'formal_n64_100trials'
CANDIDATE = ROOT / 'configs/franka_v4_candidate.yaml'
FROZEN = ROOT / 'configs/franka_formal_n64_100trials.yaml'
CANDIDATE_SHA = '235b04a4a1cefddde726a4badbedf7fcc022662b0317926756d3c6911f01df5f'
HISTORY = ('audit_pilot', 'v2_budget_sweep', 'v3_low_budget_formal', 'scene2_candidate_screening', 'v4_tangential_switching_eval')
SCENES = ('高墙与交错密柱立体障碍阵', '立体高低交错穿障', '非凸凹槽墙与动态横穿球障')
METHODS = (*BASELINES, ABLATION, SWITCHING)
DISPLAY = (ORDINARY, ANNEALED, SWITCHING)
MECHANISMS = (DUAL, ABLATION, SWITCHING)
SEEDS = tuple(range(10, 110))
N = 64
EPISODES = 'episodes_formal_1800.csv'
TOTAL_LABEL = '三场景合计'
RANK = {'碰撞': 0, '超时': 1, '成功': 2}


def history(output):
    roots = [*(RESULTS / h for h in HISTORY), *(ROOT / h for h in ('planners', 'envs', 'geometry'))]
    paths = [CANDIDATE, ROOT / 'configs/franka_v2_frozen.yaml']
    paths.extend(p for directory in roots for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    values = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}
    target = output / 'logs/历史与核心源码SHA256.json'
    if target.exists():
        assert json.loads(target.read_text(encoding='utf-8')) == values, '历史归档、核心源码或冻结配置 SHA-256 变化'
    else:
        write_json(target, values)
    return len(values)


def freeze(output):
    assert sha(CANDIDATE) == CANDIDATE_SHA
    expected = load_config(CANDIDATE)
    assert [.004, 15] == [expected['physics'][field] for field in ('timestep', 'substeps')]
    assert expected['experiment']['max_steps'] == 150 and expected['planner']['tangent_weight'] == .65
    expected['experiment'].update(budgets=[N], seeds=list(SEEDS))
    if not FROZEN.exists():
        draft = FROZEN.with_suffix('.tmp')
        draft.write_text(yaml.safe_dump(expected, allow_unicode=True, sort_keys=False), encoding='utf-8')
        draft.replace(FROZEN)
    assert load_config(FROZEN) == expected
    copy = output / FROZEN.name
    if copy.exists():
        assert sha(copy) == sha(FROZEN)
    else:
        copy.write_bytes(FROZEN.read_bytes())
    return expected


def execution(method):
    return SWITCHING if method == ABLATION else method


def dual_telemetry(planner, state, mean, key):
    """观察原始–对偶内循环的超线迭代和两梯度内积。"""
    cfg = planner.config
    with jax.default_matmul_precision('highest'):
        knots, noise = planner.sample(mean, key, 1.)
        ledger = normalized_ledgers(planner.evaluate(state, knots), cfg)
        noise = noise.reshape(planner.budget, -1)
        zero = jnp.zeros(noise.shape[-1], dtype=noise.dtype)
        limit = cfg['dual_risk_limit']

        def step(carry, i):
            offset, m, v, multiplier = carry
            ratio, risk, valid, _ = likelihood(noise, offset, ledger.risk)
            _, gt = surrogate(noise, offset, ratio, valid, ledger.task, cfg['clip'])
            _, gs = surrogate(noise, offset, ratio, valid, ledger.safety, cfg['clip'])
            direction = gt + (multiplier + cfg['dual_penalty'] * jnp.maximum(risk - limit, 0.)) * gs
            offset, m, v = adam(direction, offset, m, v, i + 1, cfg['dual_rate'])
            _, new_risk, _, _ = likelihood(noise, offset, ledger.risk)
            multiplier = jnp.clip(multiplier + cfg['dual_step'] * (new_risk - limit), 0., cfg['dual_cap'])
            flag = jnp.where(risk > limit, (gt @ gs < 0).astype(noise.dtype), jnp.nan)
            return (offset, m, v, multiplier), jnp.array([flag, jnp.nan, jnp.nan])

        _, flags = jax.lax.scan(step, (zero, zero, zero, jnp.zeros((), dtype=noise.dtype)), jnp.arange(cfg['dual_updates']))
    return jnp.concatenate((jnp.full(TANGENT_DIAGNOSTIC_START, jnp.nan), flags.ravel()))


def build_planner(task, c, name, collect=False):
    params = {**c['planner'], 'tangent_weight': 0.} if name == ABLATION else c['planner']
    p = V2Planner(task, params, execution(name), N, collect_tangent=collect and execution(name) == SWITCHING)
    if collect and name == DUAL:
        p.tangent_telemetry = jax.jit(lambda state, mean, key: dual_telemetry(p, state, mean, key))
    assert p.total_rollouts == N * (3 if name == ANNEALED else 1)
    return p


def sql(output, create=False):
    connection = sqlite3.connect(output / 'checkpoint.sqlite3')
    if create:
        connection.executescript('''
            CREATE TABLE IF NOT EXISTS parameters (label TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS episodes (
                scene INTEGER NOT NULL, seed INTEGER NOT NULL, method INTEGER NOT NULL,
                metrics TEXT NOT NULL, telemetry BLOB NOT NULL, PRIMARY KEY(scene, seed, method));
            CREATE TABLE IF NOT EXISTS selected (
                category TEXT PRIMARY KEY, scene INTEGER NOT NULL, seed INTEGER NOT NULL,
                score TEXT NOT NULL, traces BLOB NOT NULL, motions TEXT NOT NULL);
        ''')
        with connection:
            connection.execute('INSERT OR IGNORE INTO parameters VALUES (?, ?)', ('SHA256', sha(FROZEN)))
    assert connection.execute('SELECT value FROM parameters WHERE label=?', ('SHA256',)).fetchone() == (sha(FROZEN),)
    return connection


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=lambda x: x.item())


def pack(values):
    buf = BytesIO()
    np.savez_compressed(buf, **values)
    return buf.getvalue()


def unpack(content):
    with np.load(BytesIO(content), allow_pickle=False) as record:
        return dict(record)


def form_episode(task, index, method, p, seed):
    result, trace = run_episode(task, p, seed, replay_tangent=method in MECHANISMS)
    row = episode_row(task, execution(method), N, p.total_rollouts, seed, result, trace, Path('.'))
    row.pop('轨迹')
    row.update({'场景': SCENES[index], '方法': method,
                '执行成功时间秒': row['时长秒'] if result == '成功' else '',
                '初始关节微扰SHA-256': hashlib.sha256(np.asarray(trace['qpos'][0]).tobytes()).hexdigest()})
    diagnostic = np.asarray(trace['diagnostic'])
    tele = {'plan_ms': np.asarray(trace['plan_ms'], dtype=np.float64)}
    if method in MECHANISMS:
        summary = tangent_stats(diagnostic)
        tele.update(ess=diagnostic[:, ESS_LAST], chosen_zero=diagnostic[:, SELECTED] == 0,
                    triggered=diagnostic[:, SAFETY_UPDATES] > 0,
                    safe_steps=diagnostic[:, SAFETY_UPDATES].astype(np.int8),
                    conflicts=diagnostic[:, TANGENT_DIAGNOSTIC_START::3])
    else:
        summary = tangent_stats(diagnostic)
    row.update(summary)
    return row, trace, pack(tele)


def score_examples(db, scene_i, seed, metrics, traces, events):
    ours = metrics[SWITCHING]
    win, clear, seconds = ours['结局'] == '成功', ours['执行后最小真实净空毫米'], ours['时长秒']
    exact = bool(events.get('通过越台钻梁核验', False))
    rivals = [metrics[m] for m in DISPLAY[:2]]
    ordinary, annealed = rivals
    scoreboard = (
        int(win and (scene_i != 1 or exact)), int(win), int(ordinary['结局'] != '成功'),
        int(annealed['结局'] != '成功'), sum(r['结局'] == '碰撞' for r in rivals),
        annealed['时长秒'] - seconds, clear - annealed['执行后最小真实净空毫米'], clear, -seed,
    )
    choices = [(f'场景{scene_i + 1}三组对比', DISPLAY, scoreboard)]
    if scene_i == 1:
        zero = metrics[ABLATION]
        choices.append(('场景2切向投影消融', (ABLATION, SWITCHING),
                        (int(win and exact and zero['结局'] == '超时'), int(win and exact), int(win),
                         int(zero['结局'] == '超时'), zero['最终末端误差毫米'], clear, -seed)))
    for category, methods, score in choices:
        previous = db.execute('SELECT score FROM selected WHERE category=?', (category,)).fetchone()
        if previous is not None and tuple(json.loads(previous[0])) >= score:
            continue
        stored = {f'{METHODS.index(method)}_{key}': value for method in methods for key, value in traces[method].items()}
        db.execute('INSERT OR REPLACE INTO selected VALUES (?,?,?,?,?,?)',
                   (category, scene_i, seed, json_text(score), pack(stored), json_text(events)))


def episode_csv(db, output):
    data = [json.loads(row[0]) for row in db.execute('SELECT metrics FROM episodes ORDER BY scene,seed,method')]
    if data:
        tmp = output / (EPISODES + '.tmp')
        write_csv(tmp, data)
        tmp.replace(output / EPISODES)
    return len(data)


def export_examples(db, output):
    choices = []
    for category, index, seed, _, stored, raw_events in db.execute(
            'SELECT * FROM selected ORDER BY scene,category'):
        values = unpack(stored)
        for method in (ABLATION, SWITCHING) if '消融' in category else DISPLAY:
            method_i = METHODS.index(method)
            prefix = f'{method_i}_'
            row = json.loads(db.execute('SELECT metrics FROM episodes WHERE scene=? AND seed=? AND method=?',
                                        (index, seed, method_i)).fetchone()[0])
            path = Path('selected_trajectories') / f'场景{index + 1}-种子{seed}-组{method_i + 1}.npz'
            saved = {key.removeprefix(prefix): a for key, a in values.items() if key.startswith(prefix)}
            np.savez_compressed(output / path, **saved)
            choices.append({'用例': category, **row, '轨迹': path.as_posix(), '动作核验': raw_events if method == SWITCHING else ''})
    assert len(choices) == 11
    write_csv(output / 'tables/选片索引.csv', choices)


def run(c, output):
    device = require_cuda()[0]
    protected_count = history(output)
    with closing(sql(output, create=True)) as db:
        prior = {(i, seed): count for i, seed, count in db.execute('SELECT scene,seed,count(*) FROM episodes GROUP BY scene,seed')}
        assert all(count == 6 and 0 <= i < 3 and seed in SEEDS for (i, seed), count in prior.items())
        done = sum(prior.values())
        for i, scene in enumerate(c['scenes']):
            pending = [s for s in SEEDS if (i, s) not in prior]
            if not pending:
                continue
            task = FrankaV2(c, i)
            planners = {method: build_planner(task, c, method, collect=True) for method in METHODS}
            fk = jax.jit(task.fk) if i == 1 else None
            for seed in pending:
                rows, traces, samples = {}, {}, {}
                for method, planner in planners.items():
                    rows[method], traces[method], samples[method] = form_episode(task, i, method, planner, seed)
                    row = rows[method]
                    print(f"{done + len(rows)}/1800 · {row['场景']} · 种子 {seed} · {method} · {row['结局']}", flush=True)
                assert len({r['初始关节微扰SHA-256'] for r in rows.values()}) == 1
                events = {}
                if fk is not None and rows[SWITCHING]['结局'] == '成功':
                    raw = traces[SWITCHING]
                    q = np.asarray(raw['qpos'])
                    padding = c['experiment']['max_steps'] + 1 - len(q)
                    body = np.asarray(fk(np.pad(q, ((0, padding), (0, 0)), mode='edge'))[0])[:len(q)]
                    ok, events = witness_maneuvers('2B', scene, {'site': np.asarray(raw['site']), 'body': body})
                    events['通过越台钻梁核验'] = ok
                for method, row in rows.items():
                    row['动作核验三处均越台钻梁'] = events.get('通过越台钻梁核验', False) if method == SWITCHING and i == 1 else ''
                with db:
                    for method_i, method in enumerate(METHODS):
                        db.execute('INSERT INTO episodes VALUES (?,?,?,?,?)', (i, seed, method_i, json_text(rows[method]), samples[method]))
                    score_examples(db, i, seed, rows, traces, events)
                done += len(rows)
                if seed % 10 == 9:
                    assert episode_csv(db, output) == done
            jax.clear_caches()
        assert episode_csv(db, output) == done == 1800
        export_examples(db, output)
    assert history(output) == protected_count
    write_json(output / 'manifest.json', {'局数': 1800, '预算': N, '种子': list(SEEDS), '场景': list(SCENES), '方法': list(METHODS),
                                         '设备': repr(device), '候选配置SHA256': CANDIDATE_SHA,
                                         '正式配置SHA256': sha(FROZEN), '原文件哈希核验数': protected_count})


def distribution(values):
    if not len(values):
        return ('', '', '', '')
    lo, md, hi = np.percentile(values, [25, 50, 75])
    return float(md), float(lo), float(hi), float(hi - lo)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z / den * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * max(0., mid - half), 100 * min(1., mid + half)


def by_group(rows, tele, scene, method):
    total = len(rows)
    outcomes = Counter(r['结局'] for r in rows)
    result = {'场景': scene, '方法': method, '局数': total, '单轮预算': N, '每步总前向数': rows[0]['每步总前向数']}
    for label in ('成功', '碰撞', '超时'):
        result[f'{label}局'] = outcomes[label]
        result[f'{label}率%'] = 100 * outcomes[label] / total
        if label != '超时':
            result[f'{label}率Wilson95%下限'], result[f'{label}率Wilson95%上限'] = wilson(outcomes[label], total)
    elapsed = [float(r['时长秒']) for r in rows if r['结局'] == '成功']
    for key, value in zip(('到达时间中位数秒', '到达时间P25秒', '到达时间P75秒', '到达时间IQR秒'), distribution(elapsed)):
        result[key] = value
    for name in ('最终末端误差毫米', '执行后最小真实净空毫米'):
        result[name + '中位数'] = float(np.median([r[name] for r in rows]))
    timings = np.concatenate([t['plan_ms'] for t in tele])
    for p in (50, 90):
        result[f'闭环规划P{p}毫秒'] = float(np.percentile(timings, p))
    return result


def inner_group(rows, tele, scene, method):
    combined = {k: np.concatenate([t[k] for t in tele]) for k in ('ess', 'chosen_zero', 'triggered', 'safe_steps', 'conflicts')}
    conflict = combined['conflicts']
    valid = np.isfinite(conflict)
    return {'场景': scene, '方法': method, '局数': len(rows), '控制周期数': len(combined['ess']),
            '末步ESS/N中位数%': float(np.median(combined['ess'])),
            '第0点回选占比%': float(100 * combined['chosen_zero'].mean()),
            '安全分支或增广触发控制步占比%': float(100 * combined['triggered'].mean()),
            '归档执行触发迭代数': int(combined['safe_steps'].sum()), '诊断重放触发迭代数': int(valid.sum()),
            '冲突梯度迭代数': int((conflict[valid] > 0).sum()),
            '冲突梯度占比%': float(100 * conflict[valid].mean()) if valid.any() else '',
            '诊断重放分支次数差异控制步': sum(r['诊断回放分支次数差异控制步'] for r in rows)}


def summarize(output):
    grouped, inner, paired, paired_detail = [], [], [], []
    records = {}
    with closing(sql(output)) as db:
        for i, seed, method, row, telemetry in db.execute('SELECT * FROM episodes'):
            records[i, seed, method] = json.loads(row), unpack(telemetry)
    assert set(records) == set(product(range(3), SEEDS, range(6)))
    for label, indices in [(TOTAL_LABEL, range(3)), *((s, [i]) for i, s in enumerate(SCENES))]:
        for m, method in enumerate(METHODS):
            rows, telemetry = zip(*(records[i, seed, m] for i, seed in product(indices, SEEDS)))
            grouped.append(by_group(rows, telemetry, label, method))
            if method in MECHANISMS:
                inner.append(inner_group(rows, telemetry, label, method))
    by_anneal = {r['场景']: r for r in grouped if r['方法'] == ANNEALED}
    for row in grouped:
        for p in (50, 90):
            field = f'闭环规划P{p}毫秒'
            row[f'相对{ANNEALED} P{p}加速倍数'] = by_anneal[row['场景']][field] / row[field]
    champion = METHODS.index(SWITCHING)
    for m, method in enumerate(METHODS[:-1]):
        tallies = Counter()
        for i, seed in product(range(3), SEEDS):
            ours = records[i, seed, champion][0]['结局']
            theirs = records[i, seed, m][0]['结局']
            delta = RANK[ours] - RANK[theirs]
            label = '胜' if delta > 0 else '负' if delta < 0 else '平'
            tallies[label] += 1
            tallies['主推独成'] += ours == '成功' and theirs != '成功'
            tallies['对照独成'] += theirs == '成功' and ours != '成功'
            paired_detail.append({'场景': SCENES[i], '种子': seed, '主推方法': SWITCHING, '对照方法': method,
                                  '主推结局': ours, '对照结局': theirs, '配对结果': label})
        b, cc = tallies['主推独成'], tallies['对照独成']
        p = float(binomtest(b, b + cc).pvalue) if b + cc else 1.
        paired.append({'主推方法': SWITCHING, '对照方法': method, '配对数': 300, **{f'{k}局': tallies[k] for k in ('胜', '平', '负')},
                       '净胜局': tallies['胜'] - tallies['负'], '主推独成': b, '对照独成': cc,
                       'McNemar精确双侧p值': p, 'p小于0.05': p < .05})
    files = [('summary_300ep', [r for r in grouped if r['场景'] == TOTAL_LABEL]),
             ('by_scenario_100ep', [r for r in grouped if r['场景'] != TOTAL_LABEL]),
             ('inner_diagnostics', inner), ('paired_win_loss_300ep', paired), ('paired_win_loss_by_seed', paired_detail)]
    for stem, rows in files:
        write_csv(output / f'tables/{stem}.csv', rows)


def synchronize(fn):
    for _ in range(4):
        jax.block_until_ready(fn())
    samples = []
    for _ in range(25):
        start = perf_counter()
        jax.block_until_ready(fn())
        samples.append(1000 * (perf_counter() - start))
    return np.asarray(samples)


def speed(c, output):
    device = require_cuda()[0]
    results, raw = [], []
    for i, scene in enumerate(c['scenes']):
        task = FrankaV2(c, i)
        state = jax.device_put(task.reset(SEEDS[0]))
        key = jax.random.fold_in(jax.random.key(SEEDS[0]), 0)
        sample = build_planner(task, c, ORDINARY)
        knots, _ = sample.sample(sample.initial_mean(state), key, 1.)
        q, _ = jax.jit(task._servo)(state[:2], sample.spline.decode(knots))
        q = q[:, :, -1]
        time = state[2] + (1 + jnp.arange(q.shape[1], dtype=q.dtype)) * task.dt
        geometry = jax.jit(task.geometry)
        group = []
        for method in METHODS:
            p = build_planner(task, c, method)
            mean = p.initial_mean(state)
            geom_values = synchronize(lambda: geometry(q, time))
            plan_values = synchronize(lambda: p.plan(state, mean, key))
            row = {'场景': SCENES[i], '方法': method, '单轮预算': N, '每步总前向数': p.total_rollouts,
                   '预热次数': 4, '同步计时次数': 25, '输入正式种子': SEEDS[0], '设备': repr(device)}
            for pctl in (50, 90):
                row[f'单批纯几何P{pctl}毫秒'] = float(np.percentile(geom_values, pctl))
                row[f'完整规划P{pctl}毫秒'] = float(np.percentile(plan_values, pctl))
            group.append(row)
            raw.extend({'场景': SCENES[i], '方法': method, '重复序号': j, '纯几何毫秒': g, '完整规划毫秒': p}
                       for j, (g, p) in enumerate(zip(geom_values, plan_values), 1))
        reference = next(r for r in group if r['方法'] == ANNEALED)
        for r in group:
            for pctl in (50, 90):
                key_name = f'完整规划P{pctl}毫秒'
                r[f'相对{ANNEALED} P{pctl}加速倍数'] = reference[key_name] / r[key_name]
        results.extend(group)
        jax.clear_caches()
    assert len(results) == 18 and len(raw) == 450
    write_csv(output / 'tables/sync_gpu_timing.csv', results)
    write_csv(output / 'tables/sync_gpu_timing_repeats.csv', raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze', 'run', 'summary', 'speed', 'history'))
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    for sub in ('logs', 'tables', 'figures', 'videos', 'selected_trajectories'):
        (args.output / sub).mkdir(parents=True, exist_ok=True)
    c = freeze(args.output)
    if args.phase in ('freeze', 'history'):
        print(f'正式配置 SHA-256 {sha(FROZEN)} · 核验原文件 {history(args.output)} 个', flush=True)
    elif args.phase == 'run':
        run(c, args.output)
    elif args.phase == 'summary':
        summarize(args.output)
    else:
        speed(c, args.output)


if __name__ == '__main__':
    main()
