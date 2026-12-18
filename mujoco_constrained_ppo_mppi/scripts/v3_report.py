"""根据实际落盘的校准和正式数据生成 v3 报告。"""
import argparse
from ast import literal_eval
from collections import Counter, defaultdict
from pathlib import Path
import json

from ..envs.franka_v2 import FrankaV2
from ..planners import SWITCHING
from .common import write_csv
from .v2_geometry_check import rolling_witness
from .v2_report import n, table
from .v2_runner import read_rows
from .v3_formal import FROZEN, lock_history, frozen_run
from .v3_scene2 import OUT, V2_SHA, scene_config, source_config

GEOMETRY_FIELDS = ('双板内沿间距毫米', '横梁抬高毫米', '起点原生净空毫米', '目标原生净空毫米',
                   '关节直线穿透深度毫米', '末端直线穿透深度毫米', '参考路径规划球串最小净空毫米',
                   '参考闭环真实网格最小净空毫米')
GEOMETRY_HEADERS = ('内沿间距 mm', '横梁抬高 mm', '起点净空 mm', '目标净空 mm', '关节直线穿透 mm',
                    '末端直线穿透 mm', '参考球串净空 mm', '参考网格净空 mm')


def geometry_table(report, rows):
    table(report, ['版本或候选', *GEOMETRY_HEADERS],
          [[r['版本'], *(n(r.get(key, '')) for key in GEOMETRY_FIELDS)] for r in rows])


def formal_tables(report, output):
    table_dir = output / 'tables'
    common = ['N', '方法', '前向数/步', '局数', '成功 局（%）', '碰撞 局（%）', '超时 局（%）', '到达 s',
              '末端误差 mm', '执行后净空 mm', '初始净空中位数 mm', '初始净空最小值 mm',
              '规划 P50 / P90 ms', '相对三轮退火 MPPI P50 / P90']
    for title, filename, include_scene in [('跨场景 90 局总战绩', 'v3_summary_90ep', False),
                                            ('分场景 30 局明细', 'v3_by_scenario', True)]:
        report.append(f'## {title}')
        metrics = []
        for row in read_rows(table_dir / f'{filename}.csv'):
            outcome = [f"{row[key + '局']}（{n(row[key + '率%'], 1)}）" for key in ('成功', '碰撞', '超时')]
            stats = [row['单轮预算'], row['方法'], row['每步总前向数'], row['局数'], *outcome,
                     *(n(row[key]) for key in ('成功局到达时间中位数秒', '最终末端误差中位数毫米',
                                              '执行后单局最小全身净空中位数毫米', '初始全身净空中位毫米', '初始全身净空最小毫米')),
                     ' / '.join(n(row[f'规划P{p}毫秒'], 3) for p in (50, 90)),
                     ' / '.join(n(row[f'相对三轮退火 MPPI P{p}加速倍数']) + '×' for p in (50, 90))]
            metrics.append([row['场景'], *stats] if include_scene else stats)
        table(report, ['场景', *common] if include_scene else common, metrics)
    report += ['到达时间使用成功局的中位数。执行后净空取每局第 1 步至结束的全身最小值，再对各局取中位数。',
               '规划时间按组汇集全部控制步计算分位数。加速倍数为同档、同组的三轮退火 MPPI 耗时除以当前方法耗时。', '',
               '## 同种子配对胜负', '',
               f'{SWITCHING} 与对照方法逐一按同场景、同预算和同种子配对。排序为成功、超时、碰撞，结局相同计平。']
    paired = read_rows(table_dir / 'v3_paired_win_loss.csv')
    table(report, ['N', '对照方法', '配对数', '胜', '平', '负'],
          [[r[k] for k in ('单轮预算', '对照方法', '配对局数', '胜局', '平局', '负局')] for r in paired])
    report += ['## 独立同步 GPU 计时', '', '每种场景和方法先预热 4 次，再同步计时 17 次。纯几何项使用同场景、同预算的统一单批输入。']
    speed = read_rows(table_dir / 'v3_gpu_sync_speed.csv')
    table(report, ['场景', 'N', '方法', '前向数/步', '几何 P50 / P90 ms', '完整规划 P50 / P90 ms'],
          [[r[k] for k in ('场景', '单轮预算', '方法', '总前向数')] +
           [' / '.join(n(r[f'{label}P{p}毫秒'], 3) for p in (50, 90)) for label in ('纯几何单批', '完整规划')] for r in speed])
    report += ['## 内循环健康度', '', '统计单位为闭环控制步。任一内循环迭代进入保命分支或触发增广，即记该控制步触发。']
    diag = read_rows(table_dir / 'v3_inner_diagnostics.csv')
    table(report, ['场景', 'N', '方法', '控制步数', '末步 ESS/N 中位数 %', '第 0 点回选 %', '保命或增广触发 %'],
          [[r[k] for k in ('场景', '单轮预算', '方法', '有效控制步')] +
           [n(r[k]) for k in ('末步ESS占比中位数%', '第0点回选占比%', '保命或增广触发控制步占比%')] for r in diag])


def blocked_geometry(report, output, old):
    directory = output / 'calibration'
    by_key = defaultdict(dict)
    geometry = {}
    counts = []
    stages = [('broad', '平移双板和小至中等横梁调整'), ('roof', '重点调整横梁'),
              ('inner-edges', '固定双板外沿、收窄板宽'), ('width', '扩展内沿间距'),
              ('spread', '直线穿透门槛附近补查')]
    for stag, title in stages:
        checked, tested = directory / f'几何-{stag}.csv', directory / f'搜索-{stag}.csv'
        geom = read_rows(checked) if checked.exists() else []
        sampling = read_rows(tested) if tested.exists() else []
        status = Counter(row['结局'] for row in sampling)
        counts.append([title, len(geom), len(sampling) // 2, *(status[k] for k in ('成功', '超时', '碰撞'))])
        for row in geom:
            geometry[stag, tuple(float(row[k]) for k in ('左板外移毫米', '右板外移毫米', '横梁抬高毫米'))] = row
        for row in sampling:
            key = stag, tuple(float(row[k]) for k in ('左板外移毫米', '右板外移毫米', '横梁抬高毫米'))
            by_key[key][row['种子']] = row
    complete = {k: s for k, s in by_key.items() if set(s) == {'0', '1'}}
    qualified = sum(all(r['闭环成功穿缝'] == 'True' for r in pair.values()) for pair in complete.values())
    assert not qualified
    report += ['## 旧几何与闭环验收', '',
               '参考绕行路径沿原验证路点逐段按关节空间插值，每段 501 个构型。球串使用冻结的 46 球模型，网格净空使用参考指令原生闭环的全过程最小值。',
               '原 270 mm 夹缝的球串路径保有 14.11 mm 正净空，原生闭环为 23.15 mm。两项口径相差 9.05 mm，参考路径在球串模型中连通。反映球串支持函数的 35.14 mm 过包值不能直接用于扣减整段路径的最小净空。']
    geometry_table(report, [old])
    report += ['## 双种子校准', '',
               f'闭环校准仅使用种子 0、1，单轮预算为 128，方法为{SWITCHING}。穿缝要求末端按顺序通过板近沿、中面、远沿，横向处于两板内沿之间，且低于横梁下沿。成功还需在 150 步内连续 3 步进入 50 mm 目标容差。']
    table(report, ['调整', '原生几何核验候选数', '双种子闭环候选数', '成功局', '超时局', '碰撞局'], counts)
    if complete:
        far = sum(len(literal_eval(r['过板事件（时间秒，x米，z米）'])) == 3 for group in complete.values() for r in group.values())
        report += [f'{len(complete)} 个候选完成双种子闭环，共 {2 * len(complete)} 局。{far} 局检测到三处过板事件，双种子均成功穿缝并到达的候选为 {qualified} 个。', '']
        selected = min(complete, key=lambda key: max(float(s['最终末端误差毫米']) for s in complete[key].values()))
        stage, offsets = selected
        row = geometry[selected].copy()
        mode = 'trim' if stage == 'inner-edges' else 'translate'
        task = FrankaV2(scene_config(source_config(), offsets, mode), 1)
        native, steps, arrived = rolling_witness(task)
        row.update({'参考闭环真实网格最小净空毫米': native * 1000, '参考闭环控制步': steps, '参考闭环达标': arrived})
        candidate = {'版本': '双种子末端误差最小候选', **row, '校准成功穿缝': '0/2'}
        columns = list(dict.fromkeys([*old, *candidate]))
        write_csv(output / 'tables/v3_scene2_geometry_audit.csv',
                  [{k: r.get(k, '') for k in columns} for r in (old, candidate)])
        report += ['## 双种子最大末端误差最小的候选', '',
                   f'左内沿向外 {offsets[0]:g} mm，右内沿向外 {offsets[1]:g} mm，横梁抬高 {offsets[2]:g} mm。']
        geometry_table(report, [candidate])
        table(report, ['种子', '结局', '最终误差 mm', '执行后最小净空 mm', '近沿 s', '中面 s', '远沿 s'],
              [[seed, r['结局'], n(r['最终末端误差毫米']), n(r['执行后最小真实净空毫米'])] +
               [n(literal_eval(r['过板事件（时间秒，x米，z米）']).get(plane, [''])[0]) for plane in ('近沿', '中面', '远沿')]
               for seed, r in sorted(complete[selected].items())])
    isolation_file = directory / '搜索-isolation.csv'
    if isolation_file.exists():
        isolated = read_rows(isolation_file)
        report += ['## 障碍隔离诊断', '',
                   '将单个组件平移 1 m 可测量其对闭环路径的影响。这些配置单独归档。左板远移时两种子到达。单独远移右板或横梁时，两种子均超时。']
        table(report, ['左板外移 mm', '右板外移 mm', '横梁抬高 mm', '种子', '结局', '最终误差 mm'],
              [[*(r[k] for k in ('左板外移毫米', '右板外移毫米', '横梁抬高毫米', '种子', '结局')),
                n(r['最终末端误差毫米'])] for r in isolated])
    limits = directory / '几何-limits.csv'
    if limits.exists():
        fields = ('左板外移毫米', '右板外移毫米', '横梁抬高毫米')
        errors = defaultdict(dict)
        for r in read_rows(directory / '搜索-limits.csv'):
            errors[tuple(r[k] for k in fields)][r['种子']] = float(r['最终末端误差毫米'])
        report += ['## 直线穿透阈值对照', '',
                   '左板外移 214 mm、横梁远移 1 m 时仍满足 60 mm 末端直线穿透门槛，两种子均超时。左板外移 220 mm、右板外移 10 mm 时，穿透降至 58.44 mm。']
        table(report, ['左板外移 mm', '右板外移 mm', '横梁抬高 mm', '末端直线穿透 mm', '种子 0 末端误差 mm', '种子 1 末端误差 mm'],
              [[*(r[k] for k in fields), n(r['末端直线穿透深度毫米']), *(n(errors[tuple(r[k] for k in fields)][s]) for s in ('0', '1'))]
               for r in read_rows(limits)])
    report += ['## 正式矩阵状态', '',
               '场景 2 的第四项门槛未通过。正式矩阵保持 0 局，正式种子 10–39 未使用。',
               '', '[原始几何核验表](tables/v3_scene2_geometry_audit.csv) · [校准记录与轨迹](calibration/) · [运行入口](run_v3_low_budget.sh)']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    output = parser.parse_args().output
    report = ['# Franka Panda v3 正式低样本评测', '']
    count = lock_history(output)
    report += [f'v2 冻结配置 SHA-256 为 `{V2_SHA}`。控制器、环境源码和两份历史归档共 {count} 个文件通过 SHA-256 核对。', '']
    geometry_rows = read_rows(output / 'tables/v3_scene2_geometry_audit.csv')
    if not FROZEN.exists():
        blocked_geometry(report, output, geometry_rows[0])
    else:
        config = frozen_run(output)
        manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['局数'] == 900
        report += ['900 局正式闭环由 2 个预算、3 个场景、5 种方法以及种子 10–39 组成。每个场景、预算和方法组合为 30 局。三轮退火 MPPI 每步分别使用 192 与 384 条前向仿真。',
                   f"v3 配置 SHA-256 为 `{manifest['配置 SHA-256']}`。GPU 设备为 {', '.join(manifest['设备'])}。", '',
                   '## 场景 2 几何验收', '',
                   '原 270 mm 夹缝的参考路径在 46 球串模型中有 14.11 mm 正净空，原生网格闭环为 23.15 mm。冻结场景复用同一组验证路点和直线插值口径。']
        geometry_table(report, geometry_rows)
        calibrated = read_rows(output / 'calibration/冻结通过.csv')
        table(report, ['种子', 'N', '结局', '过远沿 s', '到达 s', '执行后净空 mm'],
              [[r['种子'], r['单轮预算'], r['结局'],
                n(literal_eval(r['过板事件（时间秒，x米，z米）'])['远沿'][0]),
                n(r['时长秒']), n(r['执行后最小真实净空毫米'])] for r in calibrated])
        formal_tables(report, output)
        report += ['## 图和视频', '',
                   '[低预算三联主图](figures/fig1_v3_low_budget_overview.png) · [三场景残影](figures/fig2_v3_franka_overlays_3scenes.png) · [内循环诊断](figures/fig3_v3_inner_diagnostics.png)',
                   '',
                   ' · '.join(f"[{s['name']}](videos/场景{i + 1}-执行对比.mp4)" for i, s in enumerate(config['scenes'])),
                   '', '[逐局记录](episodes.csv) · [统计表](tables/) · [冻结配置副本](运行冻结配置.yaml) · [一键复现](run_v3_low_budget.sh)']
    (output / 'v3_low_budget_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
