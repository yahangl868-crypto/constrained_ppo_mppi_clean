"""按预算和场景汇总冻结的正式闭环记录。"""
from collections import defaultdict
from pathlib import Path
import argparse
import json

import numpy as np

from ..planners import ANNEALED, DUAL, METHODS, SWITCHING
from ..planners.v2_constraints import ESS_LAST, RISK_INITIAL, RISK_LAST, RISK_SELECTED, SAFETY_UPDATES, SELECTED, TOTAL_UPDATES
from .common import write_csv, write_json
from .v2_runner import OUT, median, read_rows


def statistic(rows, output):
    dynamic = rows[0]['方法'] in (DUAL, SWITCHING)
    time, diagnosis = [], []
    successes = [float(row['时长秒']) for row in rows if row['结局'] == '成功']
    for row in rows:
        with np.load(output / row['轨迹'], allow_pickle=False) as records:
            time.extend(records['plan_ms'])
            if dynamic:
                diagnosis.extend(records['diagnostic'])
    values = np.array(diagnosis)
    count = len(rows)
    status = {outcome: sum(row['结局'] == outcome for row in rows) for outcome in ('成功', '碰撞', '超时')}
    metrics = {'局数': count, **{k + '局': v for k, v in status.items()}, **{k + '率%': v * 100 / count for k, v in status.items()},
               '成功局到达时间中位数秒': median(successes),
               '最终末端误差中位数毫米': median([float(row['最终末端误差毫米']) for row in rows]),
               '执行后单局最小全身净空中位数毫米': median([float(row['执行后最小真实净空毫米']) for row in rows]),
               '规划P50毫秒': float(np.percentile(time, 50)), '规划P90毫秒': float(np.percentile(time, 90)),
               '末步ESS占比中位数%': median(values[:, ESS_LAST]) if dynamic else '',
               '第0点回选占比%': 100 * np.mean(values[:, SELECTED] == 0) if dynamic else '',
               '保命或增广触发控制步占比%': 100 * np.mean(values[:, SAFETY_UPDATES] > 0) if dynamic else ''}
    extra = metrics.copy()
    if dynamic:
        extra.update({'有效控制步': len(values), '保命或增广迭代占比%': 100 * values[:, SAFETY_UPDATES].sum() / values[:, TOTAL_UPDATES].sum(),
                      'ESS占比P10%': float(np.percentile(values[:, ESS_LAST], 10)), 'ESS占比P90%': float(np.percentile(values[:, ESS_LAST], 90))})
        for label, k in [('初始风险', RISK_INITIAL), ('所选风险', RISK_SELECTED), ('末步风险', RISK_LAST)]:
            extra.update({label + f'P{p}': float(np.percentile(values[:, k], p)) for p in (10, 50, 90)})
    return metrics, extra


def grouped(rows, output, separate):
    groups = defaultdict(list)
    for row in rows:
        scene = row['场景'] if separate else '三场景合计'
        groups[scene, int(row['单轮预算']), row['方法']].append(row)
    stats, all_native = [], []
    for (scene, budget, method), r in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1], METHODS.index(item[0][2]))):
        info = {'场景': scene, '单轮预算': budget, '方法': method, '每步总前向数': int(r[0]['每步总前向数'])}
        summary, extra = statistic(r, output)
        stats.append({**info, **summary})
        if method in (DUAL, SWITCHING):
            all_native.append({**info, **extra})
    annealed = {(r['场景'], r['单轮预算']): r for r in stats if r['方法'] == ANNEALED}
    for row in stats:
        reference = annealed[row['场景'], row['单轮预算']]
        for p in (50, 90):
            column = f'规划P{p}毫秒'
            row[f'相对三轮退火 MPPI P{p}加速倍数'] = reference[column] / row[column]
    return stats, all_native


def calibration(output):
    rows = read_rows(output / 'episodes.csv')
    summary = []
    grouped_cases = defaultdict(list)
    for row in rows:
        grouped_cases[int(row['单轮预算']), row['方法']].append(row)
    for (budget, method), records in grouped_cases.items():
        s, d = statistic(records, output)
        summary.append({'单轮预算': budget, '方法': method, **d})
    fields = list(dict.fromkeys(key for row in summary for key in row))
    write_csv(output / '校准汇总.csv', [{key: row.get(key, '') for key in fields} for row in summary])
    eligible = [row for row in summary if row['方法'] == SWITCHING and row['单轮预算'] in (128, 256)]
    if output.name == '冻结验收':
        assert len(eligible) == 2 and all(row['局数'] == 6 for row in eligible)
        health = [{'单轮预算': row['单轮预算'], '末步ESS占比中位数%': row['末步ESS占比中位数%'],
                   '第0点回选占比%': row['第0点回选占比%'], '通过': bool(row['末步ESS占比中位数%'] >= 45
                   and row['第0点回选占比%'] < 25)} for row in eligible]
        write_json(output / '健康度验收.json', {'校准种子': [0, 1], 'ESS阈值%': 45, '回选上限%': 25, '预算': health})
        if not all(record['通过'] for record in health):
            raise ValueError(f'冻结配置内循环健康度未通过 {health}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--calibration', type=Path)
    options = parser.parse_args()
    if options.calibration:
        for row in calibration(options.calibration):
            print(row)
        return
    output = options.output
    rows = read_rows(output / 'episodes.csv')
    manifest = json.loads((output / 'manifest.json').read_text())
    assert len(rows) == 600 and manifest['正式矩阵']
    aggregate, aggregate_diag = grouped(rows, output, False)
    cases, diag = grouped(rows, output, True)
    assert len(aggregate) == 20 and all(d['局数'] == 30 for d in aggregate)
    assert len(cases) == 60 and all(d['局数'] == 10 for d in cases)
    assert len(diag + aggregate_diag) == 32
    tables = output / 'tables'
    write_csv(tables / 'sweep_summary_by_budget.csv', aggregate)
    write_csv(tables / 'sweep_by_scenario_and_budget.csv', cases)
    write_csv(tables / 'ppo_inner_diagnostics.csv', aggregate_diag + diag)


if __name__ == '__main__':
    main()
