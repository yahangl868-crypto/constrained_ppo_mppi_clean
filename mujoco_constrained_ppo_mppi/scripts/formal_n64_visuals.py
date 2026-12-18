"""以正式归档的同种子轨迹制作汇报图和 FHD 实时对比视频。"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import warnings

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from matplotlib import font_manager

from ..planners import ANNEALED, ORDINARY, SWITCHING
from ..planners.v2_constraints import RISK_SELECTED, SAFETY_UPDATES
from .common import write_csv
from .formal_n64_eval import ABLATION, DISPLAY, EPISODES, METHODS, OUT, SCENES, SEEDS, freeze
from .scene2_screening_outputs import goal_pixel
from .v2_render import Recorder, RenderModel, configure_font, read_traces
from .v2_runner import read_rows

FIGURES = ('fig1_formal_300ep_overview', 'fig2_formal_3scenes_overlays',
           'fig3_formal_ablation_and_inner', 'fig4_formal_clearance_and_time_dist')
MOVIES = ('scene1_wall_pillars_comparison.mp4', 'scene2_over_under_comparison.mp4',
          'scene3_nonconvex_dynamic_comparison.mp4', 'scene2_tangential_ablation_comparison.mp4',
          'franka_3scenes_highlight_reel.mp4')
PALETTE = ('#39688f', '#137870', '#a75b2b', '#70578e', '#78848e', '#b13450')
COLORS = dict(zip(METHODS, PALETTE))
WIDTH, HEIGHT, FPS = 1920, 1080, 25
HOLD = round(1.5 * FPS + 1e-9)
INK, MUTE, CANVAS = '#1d3547', '#4a6271', '#f1f5f7'


def set_vector_font(source, directory):
    """保留汉字轮廓和 Unicode 映射，避免 CFF 字体被 PDF 标注为 TrueType。"""
    available = Path(__file__).read_text(encoding='utf-8') + ''.join((*SCENES, *METHODS))
    codepoints = set(map(ord, available)) | set(range(32, 256))
    with TTFont(source, fontNumber=0) as original:
        if 'glyf' in original:
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=source).get_name()
            return
        selected = {point: name for point, name in original.getBestCmap().items() if point in codepoints}
        order = ['.notdef', *sorted(set(selected.values()) - {'.notdef'})]
        outlines, glyphs = original.getGlyphSet(), {}
        units = original['head'].unitsPerEm
        for name in order:
            pen = TTGlyphPen(None)
            record = DecomposingRecordingPen(outlines)
            outlines[name].draw(record)
            record.replay(Cu2QuPen(pen, max_err=units * .001, reverse_direction=True))
            glyphs[name] = pen.glyph()
        builder = FontBuilder(units, isTTF=True)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap(selected)
        builder.setupGlyf(glyphs)
        builder.setupHorizontalMetrics({name: original['hmtx'].metrics[name] for name in order})
        ascent, descent = original['hhea'].ascent, original['hhea'].descent
        builder.setupHorizontalHeader(ascent=ascent, descent=descent)
        builder.setupNameTable({'familyName': 'Franka Noto Report', 'styleName': 'Regular', 'psName': 'FrankaNotoReport-Regular'})
        builder.setupOS2(sTypoAscender=ascent, sTypoDescender=descent, usWinAscent=ascent, usWinDescent=abs(descent))
        builder.setupPost()
        path = directory / 'chart-font.ttf'
        builder.save(path)
    font_manager.fontManager.addfont(path)
    plt.rcParams['font.family'] = 'Franka Noto Report'


def num(row, key):
    return float(row[key])


def figuresave(fig, folder, name):
    fig.savefig(folder / (name + '.png'), dpi=300, facecolor='white')
    fig.savefig(folder / (name + '.pdf'), dpi=300, facecolor='white')
    plt.close(fig)


def error_95(row, label):
    rate = num(row, f'{label}率%')
    low, high = (num(row, f'{label}率Wilson95%{side}限') for side in ('下', '上'))
    return max(0., rate - low), max(0., high - rate)


def axes_style(ax, side='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=side, alpha=.25)
    ax.spines[['right', 'top']].set_visible(False)


def overview(summary, per_scene, folder):
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.7), layout='constrained')
    fig.suptitle('Franka Panda 全身避障 · N=64 正式评测', fontsize=19, weight='bold')
    x = np.arange(len(METHODS))
    left, mid, right = axes
    for i, (r, ink) in enumerate(zip(summary, PALETTE)):
        for sign, label in ((-.19, '成功'), (.19, '碰撞')):
            value = num(r, f'{label}率%')
            left.bar(i + sign, value, width=.33, color=ink if label == '成功' else 'white',
                     edgecolor=ink, hatch='///' if label == '碰撞' else None,
                     yerr=np.asarray(error_95(r, label)).reshape(2, 1), capsize=2.3, error_kw={'lw': .8})
            left.text(i + sign, value + (6 if label == '成功' else 4.9) + error_95(r, label)[1],
                      f'{value:.1f}', rotation=40, ha='center', va='bottom', fontsize=7.4, color=ink)
        p50, p90 = (num(r, f'闭环规划P{p}毫秒') for p in (50, 90))
        right.bar(i, p50, color=ink, width=.62)
        right.vlines(i, p50, p90, color=ink, lw=2)
        right.scatter(i, p90, color=ink, s=14)
        right.annotate(f"{num(r, f'相对{ANNEALED} P50加速倍数'):.2f}×", (i, p90),
                       xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8, color=ink)
    group = {(r['场景'], r['方法']): r for r in per_scene}
    for i, scene in enumerate(SCENES):
        for j, method in enumerate(METHODS):
            row = group[scene, method]
            rate = num(row, '成功率%')
            loc = i + (j - 2.5) * .122
            mid.bar(loc, rate, width=.108, color=COLORS[method],
                    yerr=np.asarray(error_95(row, '成功')).reshape(2, 1), capsize=1.7, error_kw={'lw': .62})
            if method == SWITCHING:
                mid.text(loc, rate + error_95(row, '成功')[1] + 2.5, f'{rate:.0f}%', fontsize=8,
                         ha='center', color=COLORS[method], weight='bold')
    left.set(title='三场景总成功与碰撞率', ylabel='比例（%）', ylim=(0, 120))
    mid.set(title='分场景成功率', ylabel='比例（%）', ylim=(0, 112))
    right.set(title='单步完整规划耗时', ylabel='毫秒', ylim=(0, max(num(r, '闭环规划P90毫秒') for r in summary) * 1.20))
    left.set_xticks(x, [''] * len(x))
    right.set_xticks(x, [''] * len(x))
    mid.set_xticks(np.arange(3), ['高墙与交错密柱\n立体障碍阵', '立体高低\n交错穿障', '非凸凹槽墙与\n动态横穿球障'], fontsize=8)
    left.legend(handles=[Patch(color=INK, label='成功率'), Patch(facecolor='white', edgecolor=INK, hatch='///', label='碰撞率')],
                loc='upper left', ncols=2, frameon=False, fontsize=8)
    right.legend(handles=[Patch(color=MUTE, label='P50'), Line2D([], [], color=MUTE, marker='o', lw=1, label='P90')],
                 loc='upper right', ncols=2, frameon=False, fontsize=8)
    for ax in axes:
        axes_style(ax)
    fig.legend([Patch(color=c) for c in PALETTE], METHODS, loc='outside lower center',
               ncols=3, frameon=False, fontsize=9.2)
    figuresave(fig, folder, FIGURES[0])


def camera(recorder, index, portrait=False):
    lookats = ([.33, .03, .49], [.31, .01, .46], [.33, .00, .43])
    azimuth = (140, 44, 133)
    elevation = (-34, -33, -40)
    recorder.camera.lookat[:] = lookats[index]
    recorder.camera.azimuth = azimuth[index]
    recorder.camera.elevation = elevation[index]
    recorder.camera.distance = (2.22, 2.13, 2.29)[index] * (1.23 if portrait else 1.)


def render_model(cfg, scene, width, height):
    model = RenderModel(cfg['scenes'][scene], cfg['physics'])
    model.model.vis.global_.offwidth = width
    model.model.vis.global_.offheight = height
    return model


def overlays(cfg, groups, folder):
    fig, axes = plt.subplots(3, 3, figsize=(15, 11.2))
    fig.subplots_adjust(left=.033, right=.974, bottom=.060, top=.89, hspace=.202, wspace=.033)
    fig.suptitle('Franka Panda · 三场景同种子全身轨迹残影', fontsize=18, weight='bold', y=.973)
    fig.text(.5, .932, '同一行共享初始微扰和固定机位。残影由浅至深对应运动进程，绿圈标示末端目标。', ha='center', color=MUTE, fontsize=9)
    for i, records in enumerate(groups):
        model = render_model(cfg, i, 700, 510)
        with mujoco.Renderer(model.model, width=700, height=510) as renderer:
            view = Recorder(model, renderer)
            camera(view, i)
            q0 = records[0][1]['qpos'][0]
            pixel = goal_pixel(view, q0, 0.)
            for j, (ax, (r, data)) in enumerate(zip(axes[i], records)):
                ax.imshow(view.overlay(data, COLORS[r['方法']]))
                ax.scatter(*pixel, s=48, facecolors='none', edgecolors='white', linewidths=2.)
                ax.scatter(*pixel, s=48, facecolors='none', edgecolors='#138354', linewidths=1.1)
                ax.set_axis_off()
                if not i:
                    ax.set_title(r['方法'], fontsize=11, weight='bold', color=COLORS[r['方法']])
                ax.text(.5, -.045, f"{r['结局']} · {float(r['时长秒']):.2f} s · 全身净空 {float(r['执行后最小真实净空毫米']):.1f} mm",
                        transform=ax.transAxes, ha='center', va='top', fontsize=9, color=INK)
                if not j:
                    ax.text(.024, .97, f"{SCENES[i]}\n正式种子 {r['种子']}", transform=ax.transAxes, ha='left', va='top', fontsize=9.3,
                            bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .87, 'pad': 4})
    figuresave(fig, folder, FIGURES[1])


def ablation(cfg, scenes, inner, pair, folder):
    fig = plt.figure(figsize=(16.1, 8.2), layout='constrained')
    g = fig.add_gridspec(2, 4)
    fig.suptitle(f"切向投影正式消融与机理 · 立体高低交错穿障 · 正式种子 {pair[0][0]['种子']}",
                 fontsize=17, weight='bold')
    outcomes, conflicts = [fig.add_subplot(g[0, side]) for side in (slice(0, 2), slice(2, 4))]
    lookup = {(r['场景'], r['方法']): r for r in scenes}
    mech = {(r['场景'], r['方法']): r for r in inner}
    for i, method in enumerate((ABLATION, SWITCHING)):
        xx = np.arange(3) + (i - .5) * .33
        success = [num(lookup[s, method], '成功率%') for s in SCENES]
        conflict = [num(mech[s, method], '冲突梯度占比%') for s in SCENES]
        for ax, v in ((outcomes, success), (conflicts, conflict)):
            ax.bar(xx, v, color=COLORS[method], width=.28)
            for x, estimate in zip(xx, v):
                ax.text(x, estimate + 2.4, f'{estimate:.1f}%', ha='center', va='bottom', fontsize=8, color=COLORS[method])
    for ax, title in ((outcomes, '分场景成功率 · 各 100 局'), (conflicts, '安全分支冲突梯度占比')):
        ax.set_title(title, weight='bold', fontsize=11)
        ax.set_ylim(0, 110)
        ax.set_ylabel('比例（%）')
        ax.set_xticks(range(3), ['高墙与交错密柱立体障碍阵', '立体高低交错穿障', '非凸凹槽墙与动态横穿球障'], fontsize=8)
        axes_style(ax)
    clearance, risk, triggered, distance = [fig.add_subplot(g[1, i]) for i in range(4)]
    for row, trace in pair:
        ink = COLORS[row['方法']]
        t, diag = trace['physical_time'], trace['diagnostic']
        clearance.plot(t[1:], trace['clearance'][1:] * 1000, lw=1.4, color=ink)
        risk.plot(t[:-1], diag[:, RISK_SELECTED], lw=1.4, color=ink)
        triggered.step(t[:-1], diag[:, SAFETY_UPDATES], where='post', lw=1.15, color=ink)
        distance.plot(t, 1000 * np.linalg.norm(trace['site'] - trace['site_goal'], axis=1), lw=1.4, color=ink)
    risk.axhline(cfg['planner']['switch_risk_limit'], ls='--', color=INK, lw=.85, label='红线 0.08')
    risk.legend(frameon=False, fontsize=8)
    clearance.axhline(0, ls=':', color=MUTE, lw=.8)
    distance.axhline(1000 * cfg['task']['goal_tolerance'], ls='--', color=INK, lw=.85)
    triggered.set_yticks(range(cfg['planner']['switch_updates'] + 1))
    for ax, title, unit in zip((clearance, risk, triggered, distance),
                               ('真实全身最小净空', r'所选风险雷达 $\widehat C$', '安全分支触发', '末端到目标距离'),
                               ('毫米', '无量纲', '次/步', '毫米')):
        ax.set_title(title, weight='bold', fontsize=10)
        ax.set_ylabel(unit)
        ax.set_xlabel('闭环时间（s）')
        axes_style(ax)
    captions = [f"{r['方法']} · 示例{r['结局']}" for r, _ in pair]
    fig.legend([Patch(color=COLORS[r['方法']]) for r, _ in pair], captions,
               loc='outside lower center', ncols=2, frameon=False, fontsize=8.5)
    figuresave(fig, folder, FIGURES[2])


def distributions(episodes, folder):
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.5), sharey=True)
    fig.subplots_adjust(left=.28, right=.97, bottom=.145, top=.82, wspace=.14)
    fig.suptitle('安全净空与成功局到达时间分布 · 三场景合计', fontsize=17, weight='bold', y=.963)
    for ax, value, title in zip(axes, ('执行后最小真实净空毫米', '执行成功时间秒'),
                                ('单局执行后最小全身净空（mm）', '成功局到达时间（s）')):
        arrays = [[float(r[value]) for r in episodes if r['方法'] == m and r[value] != ''] for m in METHODS]
        lines = ax.boxplot(arrays, orientation='horizontal', patch_artist=True, showfliers=True,
                           medianprops={'color': '#243847', 'linewidth': 1.4},
                           flierprops={'markersize': 2.3, 'alpha': .38, 'markeredgewidth': .65})
        for box, ink in zip(lines['boxes'], PALETTE):
            box.set_facecolor(ink)
            box.set_alpha(.73)
            box.set_edgecolor(ink)
        ax.set_xlabel(title)
        axes_style(ax, 'x')
        ax.set_ylim(len(METHODS) + .6, .38)
        if ax is axes[1]:
            for i, a in enumerate(arrays, 1):
                ax.text(1, i - .27, f'{len(a)} 局', transform=ax.get_yaxis_transform(), ha='right', color=MUTE, fontsize=8)
    axes[0].axvline(0, ls='--', color=INK, lw=.9)
    axes[0].set_yticks(range(1, 7), METHODS, fontsize=9.3)
    figuresave(fig, folder, FIGURES[3])


def font(path, size):
    return ImageFont.truetype(str(path), size)


def fitted(draw, text, path, size, width):
    while size > 13:
        chosen = font(path, size)
        if draw.textlength(text, font=chosen) <= width:
            return chosen
        size -= 1
    return font(path, size)


@contextmanager
def encoder(target):
    command = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s:v', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264',
               '-preset', 'fast', '-profile:v', 'high', '-crf', '17', '-threads', '4',
               '-pix_fmt', 'yuv420p', '-r', str(FPS), '-movflags', '+faststart', str(target)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        try:
            yield lambda frame: ffmpeg.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
        finally:
            ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError(f'视频编码失败 {target.name}')


def scene_banner(scene, seed, use_case, body_font):
    screen = Image.new('RGB', (WIDTH, HEIGHT), CANVAS)
    draw = ImageDraw.Draw(screen)
    draw.rectangle((0, 0, WIDTH, 112), fill=INK)
    draw.text((34, 54), SCENES[scene], fill='white', font=font(body_font, 39), anchor='lm')
    title = f'Franka Panda   ·   N=64   ·   正式种子 {seed}'
    draw.text((WIDTH - 36, 55), title, fill='#dceaed', font=font(body_font, 24), anchor='rm')
    draw.text((35, 1042), use_case, fill=MUTE, font=font(body_font, 18), anchor='lm')
    draw.text((WIDTH - 34, 1042), '真实物理时间 1.0×   ·   全身净空取已完成控制周期', fill=MUTE,
              font=font(body_font, 18), anchor='rm')
    return screen


def panel_head(frame, row, x, w, body_font):
    draw = ImageDraw.Draw(frame)
    ink = COLORS[row['方法']]
    draw.rectangle((x + 3, 117, x + w - 4, 218), fill='white')
    draw.rectangle((x + 3, 117, x + w - 4, 123), fill=ink)
    title = row['方法']
    draw.text((x + w / 2, 155), title, fill=ink, font=fitted(draw, title, body_font, 28, w - 38), anchor='mm')
    method = '三轮' if row['方法'] == ANNEALED else '单轮'
    draw.text((x + w / 2, 191), f"{method} {row['每步总前向数']} 条/步   ·   本局规划 P50 {float(row['规划P50毫秒']):.2f} ms",
              fill=MUTE, font=font(body_font, 20), anchor='mm')


def pane(view, row, data, pixel, time, width, height, font_path, ended=False):
    times = data['physical_time']
    t = min(time, float(times[-1]))
    k = min(int(np.searchsorted(times, t, side='right') - 1), len(times) - 1)
    if k < len(times) - 1:
        alpha = (t - times[k]) / (times[k + 1] - times[k])
        q = (1 - alpha) * data['qpos'][k] + alpha * data['qpos'][k + 1]
    else:
        q = data['qpos'][-1]
    image = view.image(q, t)
    site = view.task.data.site('tool_center').xpos
    gap = 1000 * data['clearance'][k]
    error = 1000 * np.linalg.norm(site - data['site_goal'])
    tile = Image.new('RGB', (width, height + 92), 'white')
    tile.paste(Image.fromarray(image), (0, 0))
    draw = ImageDraw.Draw(tile)
    x, y = pixel
    draw.ellipse((x-6, y-6, x+6, y+6), outline='white', width=2)
    draw.ellipse((x-5, y-5, x+5, y+5), outline='#167e48', width=1)
    hud = f'时间 t = {t:.2f} s   |   末端误差 {error:.1f} mm   |   最小净空 {gap:.1f} mm'
    draw.line((16, height + 9, width - 16, height + 9), fill='#b3c6cd', width=2)
    draw.text((width / 2, height + 48), hud, fill=INK, font=fitted(draw, hud, font_path, 23, width - 28), anchor='mm')
    if ended:
        status = row['结局']
        color = {'成功': '#126a46', '碰撞': '#ad2c44', '超时': '#ab5719'}[status]
        text = f"{status} · {t:.2f} s"
        typeface = font(font_path, 25)
        badge_width = draw.textlength(text, font=typeface) + 40
        left = width - badge_width - 17
        draw.rounded_rectangle((left, 17, width - 17, 64), radius=10, fill=color)
        draw.text((left + badge_width / 2, 40), text, fill='white', font=typeface, anchor='mm')
    return tile


def comparison_movie(cfg, scene, records, target, body_font, purpose):
    pane_width = WIDTH // len(records)
    pane_height = 676
    frame = scene_banner(scene, records[0][0]['种子'], purpose, body_font)
    for j, (row, _) in enumerate(records):
        panel_head(frame, row, j * pane_width, pane_width, body_font)
    task = render_model(cfg, scene, pane_width, pane_height)
    with mujoco.Renderer(task.model, width=pane_width, height=pane_height) as renderer, encoder(target) as write:
        view = Recorder(task, renderer)
        camera(view, scene, portrait=len(records) == 3)
        pixel = goal_pixel(view, records[0][1]['qpos'][0], 0.)
        final_time = max(float(data['physical_time'][-1]) for _, data in records)
        active_frames = math.ceil(final_time * FPS - 1e-9)
        ended_tiles = {}

        def draw_at(t):
            for i, (r, track) in enumerate(records):
                done = t >= track['physical_time'][-1]
                if done and i in ended_tiles:
                    tile = ended_tiles[i]
                else:
                    tile = pane(view, r, track, pixel, t, pane_width, pane_height, body_font, ended=done)
                    if done:
                        ended_tiles[i] = tile
                frame.paste(tile, (i * pane_width, 222))
            for i in range(1, len(records)):
                x = i * pane_width
                ImageDraw.Draw(frame).line((x, 117, x, 988), fill='#adc1c9', width=2)
            return frame

        for n in range(active_frames):
            write(draw_at(n / FPS))
        last = draw_at(final_time).copy()
        for _ in range(HOLD):
            write(last)
    print(f'视频完成 {target.name} · {active_frames + HOLD} 帧', flush=True)
    return active_frames + HOLD


def title_card(scene, scene_rows, target, body_font):
    frame = Image.new('RGB', (WIDTH, HEIGHT), INK)
    draw = ImageDraw.Draw(frame)
    draw.text((110, 190), 'Franka Panda   ·   全身避障   ·   N=64', fill='#b6dce1', font=font(body_font, 37))
    draw.text((108, 311), SCENES[scene], fill='white', font=font(body_font, 73))
    draw.rectangle((110, 448, 1810, 452), fill='#548c95')
    for i, method in enumerate(DISPLAY):
        row = next(r for r in scene_rows if r['场景'] == SCENES[scene] and r['方法'] == method)
        left = 110 + 565 * i
        draw.text((left, 610), method, fill='#dfe8ec', font=fitted(draw, method, body_font, 27, 530))
        draw.text((left, 699), f"{num(row, '成功率%'):.0f}%", fill='#ffb9c6' if method == SWITCHING else 'white', font=font(body_font, 55))
        draw.text((left, 787), '正式评测成功率 · 每方法 100 局', fill='#bed4da', font=font(body_font, 20))
    with encoder(target) as write:
        for _ in range(HOLD):
            write(frame)


def media_info(path):
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                     '-show_entries', 'stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,duration',
                                     '-of', 'json', str(path)])
    (track,) = json.loads(probe)['streams']
    assert (track['codec_name'], track['pix_fmt'], track['width'], track['height'], track['avg_frame_rate']) == (
        'h264', 'yuv420p', WIDTH, HEIGHT, '25/1')
    with path.open('rb') as source:
        boxes = []
        while header := source.read(8):
            length, label = int.from_bytes(header[:4], 'big'), header[4:]
            boxes.append(label)
            if length == 1:
                length = int.from_bytes(source.read(8), 'big')
                source.seek(length - 16, 1)
            elif length >= 8:
                source.seek(length - 8, 1)
            else:
                break
    assert boxes.index(b'moov') < boxes.index(b'mdat'), 'MP4 faststart 原子顺序不符'
    return {'视频文件': path.name, '编码': 'H.264 (libx264)', '像素格式': 'yuv420p', 'faststart': True,
            '分辨率': f'{WIDTH}×{HEIGHT}', '帧率': FPS, '帧数': int(track['nb_frames']),
            '时长秒': float(track['duration']), '文件大小字节': path.stat().st_size}


def render_movies(cfg, groups, pair, per_scene, output, body_font):
    videos = output / 'videos'
    metadata = []
    for i, records in enumerate([*groups, pair]):
        scene = i if i < 3 else 1
        title = '同种子三方法闭环对比' if i < 3 else '同种子切向投影消融对照'
        target = videos / MOVIES[i]
        frames = comparison_movie(cfg, scene, records, target, body_font, title)
        info = media_info(target)
        assert info['帧数'] == frames
        metadata.append({**info, '场景': SCENES[scene], '正式种子': records[0][0]['种子'], '统一结束定格帧': HOLD})
    with TemporaryDirectory(prefix='串联-', dir=videos) as work:
        directory = Path(work)
        segments = []
        for i in range(3):
            card = directory / f'card{i + 1}.mp4'
            title_card(i, per_scene, card, body_font)
            assert media_info(card)['帧数'] == HOLD
            segments.extend((card, videos / MOVIES[i]))
        playlist = directory / 'concat.txt'
        playlist.write_text(''.join(f"file '{item.resolve().as_posix()}'\n" for item in segments), encoding='utf-8')
        reel = videos / MOVIES[4]
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(playlist), '-c', 'copy',
                        '-movflags', '+faststart', str(reel)], check=True)
    info = media_info(reel)
    assert info['帧数'] == 3 * HOLD + sum(r['帧数'] for r in metadata[:3])
    metadata.append({**info, '场景': '三场景串联', '正式种子': ' / '.join(r['正式种子'] for r in metadata[:3]), '统一结束定格帧': HOLD})
    write_csv(output / 'tables/视频清单.csv', metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--only-figures', action='store_true')
    opts = parser.parse_args()
    out = opts.output
    cfg = freeze(out)
    summary, scenes, inner, episodes, choices = (read_rows(out / p) for p in
        ('tables/summary_300ep.csv', 'tables/by_scenario_100ep.csv', 'tables/inner_diagnostics.csv', EPISODES, 'tables/选片索引.csv'))
    assert len(episodes) == 1800 and len(choices) == 11
    groups = [read_traces(out, [r for r in choices if r['用例'] == f'场景{i + 1}三组对比']) for i in range(3)]
    pair = read_traces(out, [r for r in choices if r['用例'] == '场景2切向投影消融'])
    for series in [*groups, pair]:
        assert len({(r['场景'], r['种子']) for r, _ in series}) == 1 and int(series[0][0]['种子']) in SEEDS
    with TemporaryDirectory(prefix='字体-', dir=out) as tmp, warnings.catch_warnings():
        warnings.filterwarnings('error', message='Glyph .* missing from font')
        body_font = configure_font(Path(tmp))
        set_vector_font(body_font, Path(tmp))
        plt.rcParams['pdf.fonttype'] = 42
        overview(summary, scenes, out / 'figures')
        overlays(cfg, groups, out / 'figures')
        ablation(cfg, scenes, inner, pair, out / 'figures')
        distributions(episodes, out / 'figures')
        if not opts.only_figures:
            render_movies(cfg, groups, pair, scenes, out, body_font)


if __name__ == '__main__':
    main()
