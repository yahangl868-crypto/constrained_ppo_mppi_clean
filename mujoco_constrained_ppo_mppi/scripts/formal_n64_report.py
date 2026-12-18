"""核验正式交付物并从原始战绩生成汇报文档。"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import subprocess

from PIL import Image

from ..planners import ANNEALED, SWITCHING
from .common import write_json
from .formal_n64_eval import (ABLATION, EPISODES, FROZEN, METHODS, OUT, SCENES, SEEDS, freeze, history)
from .formal_n64_visuals import FIGURES, HOLD, MOVIES, media_info
from .v2_runner import read_rows


def fmt(x, precision=2):
    return f'{float(x):.{precision}f}' if x != '' else '—'


def table(headers, rows):
    return ['', '| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows], '']


def group_tables(header, rows, by_scene):
    name = ['场景'] if by_scene else []
    columns = [*name, '方法', '局数', '成功 / 碰撞 / 超时 局（%）', '成功率 Wilson 95% 区间',
               '到达中位数 / IQR s', '到达 P25 / P75 s', '最终误差中位数 mm', '执行后最小净空中位数 mm',
               '闭环规划 P50 / P90 ms', '相对三轮退火 MPPI P50 / P90']
    rows_out = []
    for row in rows:
        counts = ' / '.join(f"{row[label+'局']}（{fmt(row[label+'率%'],1)}%）" for label in ('成功', '碰撞', '超时'))
        ci = '–'.join(fmt(row[f'成功率Wilson95%{label}限'], 1) for label in ('下', '上')) + '%'
        arrival = ' / '.join(fmt(row[field]) for field in ('到达时间中位数秒', '到达时间IQR秒'))
        bounds = ' / '.join(fmt(row[field]) for field in ('到达时间P25秒', '到达时间P75秒'))
        plan = ' / '.join(fmt(row[f'闭环规划P{p}毫秒'], 3) for p in (50, 90))
        acceleration = ' / '.join(fmt(row[f'相对{ANNEALED} P{p}加速倍数']) + '×' for p in (50, 90))
        prefix = [row['场景']] if by_scene else []
        rows_out.append([*prefix, row['方法'], row['局数'], counts, ci, arrival, bounds,
                         fmt(row['最终末端误差毫米中位数']), fmt(row['执行后最小真实净空毫米中位数']), plan, acceleration])
    return [header, *table(columns, rows_out)]


def validate(output, data, summaries, per_scenes, pairs, inner, timings, videos, choices):
    assert [len(x) for x in (data, summaries, per_scenes, pairs, inner, timings, videos, choices)] == [1800, 6, 18, 5, 12, 18, 5, 11]
    index = {(r['场景'], r['方法'], int(r['种子'])): r for r in data}
    assert set(index) == set(product(SCENES, METHODS, SEEDS))
    for i, seed in product(SCENES, SEEDS):
        rows = [index[i, method, seed] for method in METHODS]
        assert len({r['初始关节微扰SHA-256'] for r in rows}) == 1
        assert all(int(r['每步总前向数']) == 64 * (3 if r['方法'] == ANNEALED else 1) for r in rows)
    for row in summaries + per_scenes:
        matching = [r for r in data if row['方法'] == r['方法'] and (row in summaries or row['场景'] == r['场景'])]
        actual = Counter(r['结局'] for r in matching)
        assert len(matching) == int(row['局数']) and all(actual[k] == int(row[k + '局']) for k in ('成功', '超时', '碰撞'))
    assert all(sum(int(row[k]) for k in ('胜局', '平局', '负局')) == 300 for row in pairs)
    assert all(row['同步计时次数'] == '25' and row['预热次数'] == '4' for row in timings)
    for ch in choices:
        entry = index[ch['场景'], ch['方法'], int(ch['种子'])]
        assert all(entry[key] == ch[key] for key in ('结局', '最终末端误差毫米', '初始关节微扰SHA-256'))
        assert (output / ch['轨迹']).is_file()
    checkpoints = {r['用例']: r['种子'] for r in choices}
    for i, row in enumerate(videos[:4]):
        key = f'场景{i + 1}三组对比' if i < 3 else '场景2切向投影消融'
        assert checkpoints[key] == row['正式种子'] and row['视频文件'] == MOVIES[i]
    for row in videos:
        media = media_info(output / 'videos' / row['视频文件'])
        assert media['帧数'] == int(row['帧数']) and media['文件大小字节'] == int(row['文件大小字节'])
    for name in FIGURES:
        png = output / 'figures' / (name + '.png')
        with Image.open(png) as im:
            assert im.format == 'PNG' and min(im.size) >= 1200 and all(abs(v - 300) < .01 for v in im.info['dpi'])
            im.verify()
        pdf = output / 'figures' / (name + '.pdf')
        fonts = subprocess.check_output(['pdffonts', str(pdf)], text=True)
        assert len(fonts.splitlines()) > 2 and 'yes' in fonts.splitlines()[2], 'PDF 应嵌入可缩放文本字体'
        info = dict(line.split(':', 1) for line in subprocess.check_output(['pdfinfo', str(pdf)], text=True).splitlines() if ':' in line)
        assert info['Pages'].strip() == '1'
    return history(output)


def present(output, summary, by_scene, pairs, inner, timing, videos, chosen, history_count):
    winner = next(r for r in summary if r['方法'] == SWITCHING)
    contrasts = {r['对照方法']: r for r in pairs}
    opposing = contrasts[ANNEALED]
    stats = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    our_speed = [r for r in timing if r['方法'] == SWITCHING]
    ratio = [float(r[f'相对{ANNEALED} P50加速倍数']) for r in our_speed]
    our_fig3 = next(r for r in chosen if '消融' in r['用例'] and r['方法'] == SWITCHING)
    zero_fig3 = next(r for r in chosen if '消融' in r['用例'] and r['方法'] == ABLATION)
    motion = json.loads(our_fig3['动作核验'])
    scene_by_method = {(r['场景'], r['方法']): r for r in by_scene}
    s2_zero, s2_on = (scene_by_method[SCENES[1], m] for m in (ABLATION, SWITCHING))
    s2_collision = ('两组均零碰撞' if s2_zero['碰撞局'] == s2_on['碰撞局'] == '0' else
                    f"两组分别碰撞 {s2_zero['碰撞局']} 局和 {s2_on['碰撞局']} 局")
    text = [
        '# Franka Panda 全身避障 · N=64 正式评测', '',
        f"**{SWITCHING} 在 300 局中成功 {winner['成功局']} 局（{fmt(winner['成功率%'],1)}%），碰撞 {winner['碰撞局']} 局。** "
        f"成功率 Wilson 95% 区间为 {fmt(winner['成功率Wilson95%下限'],1)}%–{fmt(winner['成功率Wilson95%上限'],1)}%。"
        f"对 {ANNEALED} 的同种子净胜为 {int(opposing['净胜局']):+d} 局，闭环单步 P50 为 {fmt(winner['闭环规划P50毫秒'],3)} ms，"
        f"相对加速 {fmt(winner[f'相对{ANNEALED} P50加速倍数'])} 倍。", '',
        f"场景 2 的切向投影将成功局数从 {s2_zero['成功局']}/100 提升至 {s2_on['成功局']}/100，"
        f"{s2_collision}。"
        f"三场景独立 GPU 同步计时中，主推方法相对 {ANNEALED} 的完整规划 P50 加速为 {min(ratio):.2f}–{max(ratio):.2f} 倍。", '',
        '1800 局由 3 个场景、6 组方法和 100 个正式种子组成。正式种子为 10–109，每场景每组 100 局。'
        '各同场景同种子组的初始关节数组哈希一致。三轮退火 MPPI 每步执行 192 条前向仿真，其余组为 64 条。'
        '物理子步为 0.004 s，控制周期为 0.060 s，最长 150 个控制周期。', '',
        f"正式配置 SHA-256 为 `{stats['正式配置SHA256']}`。NVIDIA 设备为 {stats['设备']}。历史归档与核心源码共 {history_count} 个文件通过哈希核验。 "
        f"[正式冻结配置]({FROZEN.name})", '',
        f'![正式评测总览](figures/{FIGURES[0]}.png)', '',
        '误差棒给出按各组局数计算的 Wilson 95% 区间。闭环计时分位数使用分组内全部控制周期。'
        '执行后最小净空逐局计算，剔除初始态。成功局到达时间 IQR 为 P75 减 P25。', '',
    ]
    text.extend(group_tables('## 跨场景 300 局总战绩', summary, False))
    text.extend(group_tables('## 分场景 100 局明细', by_scene, True))
    text += ['## 300 对同种子胜负', '',
             '胜、平、负按成功、超时、碰撞的三级顺序逐对计算。McNemar 精确双侧检验仅使用成功状态不同的配对。']
    text += table(['对照方法', '配对数', '胜 / 平 / 负', '净胜局', '主推独成 / 对照独成', 'McNemar 精确双侧 p 值'],
                  [[r['对照方法'], r['配对数'], ' / '.join(r[k] for k in ('胜局','平局','负局')), f"{int(r['净胜局']):+d}",
                    f"{r['主推独成']} / {r['对照独成']}", f"{float(r['McNemar精确双侧p值']):.4g}"] for r in pairs])
    text += ['## 切向投影消融与内循环健康度', '',
             '冲突梯度占比按诊断重放中超过各自风险红线的内循环迭代计算，冲突判定为任务梯度与安全梯度的内积小于零。'
             'ESS/N、第 0 点回选与安全分支或增广触发率使用执行日志。回放分支差异列记录重放与执行触发次数不同的控制步数。']
    text += table(['场景', '方法', '局数', '末步 ESS/N %', '第 0 点回选 %', '触发控制步 %', '冲突梯度 %', '诊断重放分支差异步数'],
                  [[r['场景'], r['方法'], r['局数'], *[fmt(r[k]) for k in ('末步ESS/N中位数%', '第0点回选占比%',
                    '安全分支或增广触发控制步占比%', '冲突梯度占比%')], r['诊断重放分支次数差异控制步']] for r in inner])
    text += [f"场景 2 的消融示例使用正式种子 {our_fig3['种子']}，{ABLATION}结局为{zero_fig3['结局']}，{SWITCHING}结局为{our_fig3['结局']}。"]
    if motion.get('通过越台钻梁核验'):
        text += [f"末端、前臂和腕部均按顺序越台与钻梁，其中腕部在第 {motion['腕部越台步']} 步越台、第 {motion['腕部钻梁步']} 步钻梁。"]
    text += ['', f'![切向投影正式消融与内循环](figures/{FIGURES[2]}.png)', '', '## 独立同步 GPU 规划计时', '',
             '每场景每组在同一正式种子 10 的初始状态预热 4 次，测量 25 次。'
             '纯几何使用相同的 64 条已预测关节轨迹与预测时刻组成一批。完整规划计时包含各方法实际执行的采样和全部更新。']
    text += table(['场景', '方法', '每步前向数', '单批纯几何 P50 / P90 ms', '完整规划 P50 / P90 ms', '相对三轮退火 MPPI P50 / P90'],
                  [[r['场景'],r['方法'],r['每步总前向数'], ' / '.join(fmt(r[f'单批纯几何P{p}毫秒'],3) for p in (50,90)),
                    ' / '.join(fmt(r[f'完整规划P{p}毫秒'],3) for p in (50,90)),
                    ' / '.join(fmt(r[f'相对{ANNEALED} P{p}加速倍数']) + '×' for p in (50,90))] for r in timing])
    text += ['## 同种子示例与执行分布', '',
             '每个对比示例使用对应正式归档中的同种子局。优先选择主推方法零碰撞成功、对照碰撞或超时的案例，场景 2 同时核验越台和钻梁。']
    text += table(['用例', '场景', '正式种子', '方法', '结局', '时长秒', '执行后全身最小净空 mm'],
                  [[r[k] for k in ('用例', '场景', '种子', '方法', '结局')] +
                   [fmt(r[k]) for k in ('时长秒', '执行后最小真实净空毫米')] for r in chosen])
    text += [f'![三场景同种子全身轨迹残影](figures/{FIGURES[1]}.png)', '',
             f'![执行净空与成功局到达时长分布](figures/{FIGURES[3]}.png)', '',
             '## 汇报视频', '',
             '视频为 1920×1080、25 fps，采用 H.264、yuv420p 和 faststart。关节位置在相邻控制时刻间插值，'
             '动态障碍按实际物理时间更新。各画幅结束后固定最终姿态。片尾定格和串联标题卡均以 38 帧实现约 1.5 秒。']
    text += table(['视频', '场景', '正式种子', '分辨率', '时长秒', '文件大小 MiB'],
                  [[f"[{r['视频文件']}](videos/{r['视频文件']})", r['场景'], r['正式种子'], r['分辨率'],
                    fmt(r['时长秒']), fmt(float(r['文件大小字节']) / (1024 ** 2))] for r in videos])
    text += ['## 数据与复现', '',
             f'[{EPISODES}]({EPISODES}) · [跨场景总表](tables/summary_300ep.csv) · [分场景明细](tables/by_scenario_100ep.csv) · '
             '[胜负配对](tables/paired_win_loss_300ep.csv) · [内循环健康度](tables/inner_diagnostics.csv) · '
             '[同步计时](tables/sync_gpu_timing.csv) · [一键复现](run_formal_n64_100trials.sh)', '',
             ' · '.join(f'[图 {j} 矢量 PDF](figures/{stem}.pdf)' for j, stem in enumerate(FIGURES, 1))]
    return text


def optional_docx(path, markdown, output):
    try:
        from docx import Document
        from docx.shared import Inches
    except ModuleNotFoundError as error:
        if error.name != 'docx':
            raise
        return False
    document = Document()
    lines = iter(markdown)
    for line in lines:
        if line.startswith('# '):
            document.add_heading(line[2:], level=0)
        elif line.startswith('## '):
            document.add_heading(line[3:], level=1)
        elif line.startswith('!['):
            absolute = output / line.split('](', 1)[1].rsplit(')', 1)[0]
            document.add_picture(str(absolute), width=Inches(6.2))
        elif line.startswith('| '):
            headings = [v.strip() for v in line.strip('|').split('|')]
            tab = document.add_table(rows=1, cols=len(headings))
            tab.style = 'Light Shading Accent 1'
            for cell, label in zip(tab.rows[0].cells, headings):
                cell.text = label
            next(lines)
            for part in lines:
                if not part.startswith('| '):
                    break
                for cell, value in zip(tab.add_row().cells, part.strip('|').split('|')):
                    cell.text = value.strip()
        elif line:
            document.add_paragraph(line.replace('**', ''))
    document.save(path)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output
    freeze(output)
    files = (EPISODES, 'tables/summary_300ep.csv', 'tables/by_scenario_100ep.csv', 'tables/paired_win_loss_300ep.csv',
             'tables/inner_diagnostics.csv', 'tables/sync_gpu_timing.csv', 'tables/视频清单.csv', 'tables/选片索引.csv')
    data, summaries, details, pairs, inner, timing, videos, choices = [read_rows(output / f) for f in files]
    checks = validate(output, data, summaries, details, pairs, inner, timing, videos, choices)
    markdown = present(output, summaries, details, pairs, inner, timing, videos, choices, checks)
    (output / 'formal_n64_100trials_report.md').write_text('\n'.join(markdown) + '\n', encoding='utf-8')
    word = optional_docx(output / 'formal_n64_100trials_report.docx', markdown, output)
    write_json(output / 'logs/交付核验.json', {'逐局数': 1800, '配对基准数': 300, 'PDF': len(FIGURES), 'PNG': len(FIGURES),
                                          'MP4': len(MOVIES), 'DOCX已导出': word, '原有文件哈希通过数': checks})
    print(f'已核验 1800 局、4 组 PNG/PDF、5 个 FHD MP4、{checks} 个原有文件哈希', flush=True)


if __name__ == '__main__':
    main()
