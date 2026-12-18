"""从冻结评测轨迹重绘残影、对比与诊断，编码三场景 MP4。"""
import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from fontTools.ttLib import TTFont
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..envs.franka_avoidance import load_config
from ..envs.franka_model import build_franka, camera_for_franka
from ..planners import DUAL, METHODS, SWITCHING
from .common import RESULTS

COLORS = ('#316789', '#00887a', '#a25928', '#744f89', '#a73548')


def configure_font(output):
    supported = ('Noto Sans CJK SC', 'Noto Sans SC', 'WenQuanYi Micro Hei', 'Microsoft YaHei', 'SimHei')
    files = {font.name: font.fname for font in font_manager.fontManager.ttflist}
    path = next((files[name] for name in supported if name in files), None)
    if path is None:
        for preferred in supported:
            result = subprocess.run(['fc-match', '-f', '%{family}\n%{file}\n%{index}', preferred],
                                    capture_output=True, text=True, check=True).stdout.splitlines()
            if len(result) != 3 or preferred not in result[0].split(','):
                continue
            _, filename, index = result
            if index == '0':
                path = filename
            else:
                path = output / 'chinese-font.otf'
                with TTFont(filename, fontNumber=int(index)) as font:
                    font.save(path)
            break
    if path is None:
        path = next((files[n] for n in ('Noto Sans CJK JP', 'Noto Serif CJK JP') if n in files), None)
    if path is None:
        raise RuntimeError('找不到可绘制中文的字体。')
    font_manager.fontManager.addfont(path)
    family = font_manager.FontProperties(fname=path).get_name()
    plt.rcParams.update({'font.family': family, 'axes.unicode_minus': False, 'figure.dpi': 120,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelcolor': '#29333d',
                         'xtick.color': '#44515c', 'ytick.color': '#44515c'})
    return path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def scene_model(scene, config, site_goal):
    physics = config['physics']
    model, _, _ = build_franka(scene['obstacles'], physics['table_z'], site_goal, physics['timestep'])
    return model


class SceneRender:
    def __init__(self, model, renderer):
        self.model, self.renderer = model, renderer
        self.data = mujoco.MjData(model)
        self.camera = camera_for_franka()
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:5] = 0

    def frame(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
        return self.renderer.render().copy()

    def mask(self):
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
        segmentation = self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        geom_id = np.clip(segmentation[..., 0], 0, self.model.ngeom - 1)
        return ((segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                & (segmentation[..., 0] >= 0) & (self.model.geom_bodyid[geom_id] > 0))

    def overlay(self, trajectory, color):
        # 背景先移除初始机械臂，再按时间和可见深度叠加各帧机器人区域。
        start = self.frame(trajectory[0])
        background = self.options.geomgroup[2].copy()
        self.options.geomgroup[2] = 0
        canvas = self.frame(trajectory[0]).astype(np.float32)
        self.options.geomgroup[2] = background
        self.frame(trajectory[0])
        initial_mask = self.mask()
        canvas[initial_mask] = .32 * start[initial_mask] + .68 * canvas[initial_mask]
        # 目标点和静态环境保留自正常深度图，只有机器人像素随时间叠加。
        canvas[~initial_mask] = start[~initial_mask]
        indices = np.unique(np.linspace(1, len(trajectory) - 1, 6, dtype=int))
        tint = np.asarray(matplotlib.colors.to_rgb(color)) * 255
        for index in indices:
            frame = self.frame(trajectory[index])
            mask = self.mask()
            fraction = index / max(1, len(trajectory) - 1)
            alpha = .26 + .42 * fraction
            if index == len(trajectory) - 1:
                alpha = 1
            canvas[mask] = (1 - alpha) * canvas[mask] + alpha * (.73 * frame[mask] + .27 * tint)
        return np.clip(canvas, 0, 255).astype(np.uint8)


def overlay_figure(scene, entries, renderer, output):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    fig.subplots_adjust(left=.018, right=.982, top=.87, bottom=.09, hspace=.37, wspace=.06)
    fig.suptitle(f"{scene['name']} · 种子 {entries[0][0]['种子']} · 全身轨迹残影", fontsize=17, weight='bold', y=.96)
    for ax, (row, data), color in zip(axes.flat, entries, COLORS):
        ax.imshow(renderer.overlay(data['qpos'], color))
        ax.set_title(row['方法'], color=color, fontsize=11, weight='bold')
        ax.set_xlabel(f"{row['结局']} · {float(row['时长（秒）']):.2f} 秒 · 最小净空 {float(row['最小净空（毫米）']):.1f} 毫米")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes.flat[-1]
    ax.axis('off')
    ax.text(.05, .55, '残影由浅到深表示时间推进\n绿色球为末端目标\n青色为圆柱，橙色为箱体，黄色为球形障碍',
            transform=ax.transAxes, color='#44515c', fontsize=12, linespacing=1.8)
    fig.savefig(output, dpi=240, facecolor='white')
    plt.close(fig)


def diagnostics_figure(scene, entries, config, output):
    fig, axes = plt.subplots(4, 1, figsize=(11, 10.5), layout='constrained', sharex=True)
    fig.suptitle(f"{scene['name']} · 种子 {entries[0][0]['种子']} · 闭环诊断", fontsize=16, weight='bold')
    switches = axes[2].twinx()
    switches.spines['right'].set_visible(True)
    for (row, record), color in zip(entries, COLORS):
        dt = float(record['dt'])
        time = np.arange(len(record['clearance'])) * dt
        axes[0].plot(time, 1000 * record['clearance'], color=color, label=row['方法'])
        if row['方法'] in (DUAL, SWITCHING):
            axes[1].plot(time[1:], record['diagnostic'][:, 1], color=color, label=row['方法'])
            key = 'dual_risk_limit' if row['方法'] == DUAL else 'switch_risk_limit'
            axes[1].axhline(config['planner'][key], color=color, linestyle='--', linewidth=.8)
        if row['方法'] == DUAL:
            axes[2].plot(time[1:], record['diagnostic'][:, 2], color=color)
        elif row['方法'] == SWITCHING:
            switches.step(time[1:], record['diagnostic'][:, 4], where='post', color=color)
        axes[3].plot(time[1:], record['plan_ms'], color=color, alpha=.85)
    axes[0].axhline(0, color='#2b3134', linestyle='--', linewidth=.9)
    axes[0].set_ylabel('全身最小净空（毫米）')
    axes[1].set_ylabel('紧迫风险的 SNIS 估计')
    axes[2].set_ylabel('增广拉格朗日乘子', color=COLORS[3])
    switches.set_ylabel('当步安全更新次数', color=COLORS[4])
    switches.set_yticks(range(config['planner']['switch_updates'] + 1))
    axes[3].set_ylabel('单步规划时间（毫秒）')
    axes[3].set_xlabel('控制时间（秒）')
    axes[0].legend(ncol=2, fontsize=8.5, frameon=False)
    axes[1].legend(ncol=2, fontsize=8.5, frameon=False)
    for ax in axes:
        ax.grid(alpha=.22)
    fig.savefig(output, dpi=240, facecolor='white')
    plt.close(fig)


def comparison(scenes, summary, output):
    fig, axes = plt.subplots(3, 3, figsize=(15, 9.6), layout='constrained', sharey=True, sharex='row')
    fig.suptitle('Franka Panda 全身避障先导评测 · 局数、净空与到达时间', fontsize=16, weight='bold')
    positions = np.arange(len(METHODS))
    for scene, (ax, gap_ax, time_ax) in zip(scenes, axes.T):
        lookup = {row['方法']: row for row in summary if row['场景'] == scene['name']}
        left = np.zeros(len(METHODS))
        for state, color in [('成功', '#287b68'), ('碰撞', '#b4554d'), ('超时', '#8b98a3')]:
            counts = np.array([int(lookup[method][state]) for method in METHODS])
            bars = ax.barh(positions, counts, height=.62, color=color, left=left, label=state)
            ax.bar_label(bars, [str(count) if count else '' for count in counts], label_type='center', color='white')
            left += counts
        ax.set_title(scene['name'], fontsize=12, weight='bold')
        ax.set_xlabel('局数')
        ax.set_xticks(np.arange(int(max(left)) + 1))
        ax.set_yticks(positions, METHODS)
        gap = [float(lookup[method]['单局最小净空中位数（毫米）']) for method in METHODS]
        times = [float(lookup[method]['到达时间中位数（秒）'] or np.nan) for method in METHODS]
        gap_ax.barh(positions, gap, color=COLORS, height=.52)
        gap_ax.axvline(0, linewidth=.8, color='#3e4a50')
        gap_ax.set_xlabel('单局最小净空中位数（毫米）')
        time_ax.scatter(times, positions, c=COLORS, s=40, zorder=3)
        time_ax.set_xlabel('成功局到达时间中位数（秒）')
        for panel in (ax, gap_ax, time_ax):
            panel.grid(axis='x', alpha=.24)
            panel.set_axisbelow(True)
            panel.tick_params(axis='x', labelbottom=True)
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(output, dpi=240, facecolor='white')
    plt.close(fig)


def video(scene, entries, render, path, font_path):
    tile_w, tile_h = render.renderer.width, render.renderer.height
    line_height, header = 42, 44
    heading = ImageFont.truetype(font_path, 23)
    label = ImageFont.truetype(font_path, 16)
    count = max(len(data['qpos']) for _, data in entries)
    dt = float(entries[0][1]['dt'])
    with imageio.get_writer(path, fps=1 / dt, codec='libx264', macro_block_size=2, quality=8) as writer:
        for index in range(count):
            canvas = Image.new('RGB', (3 * tile_w, 2 * (tile_h + line_height) + header), '#f3f5f7')
            draw = ImageDraw.Draw(canvas)
            draw.text((13, 8), f"{scene['name']} · 种子 {entries[0][0]['种子']} · {index * dt:.2f} 秒", font=heading, fill='#192a34')
            for k, ((row, data), color) in enumerate(zip(entries, COLORS)):
                j = min(index, len(data['qpos']) - 1)
                x, y = (k % 3) * tile_w, header + (k // 3) * (tile_h + line_height)
                canvas.paste(Image.fromarray(render.frame(data['qpos'][j])), (x, y))
                draw.text((x + 10, y + tile_h + 1), row['方法'], font=label, fill=color)
                status = row['结局'] if index >= len(data['qpos']) - 1 else '运行中'
                draw.text((x + 10, y + tile_h + 20), f"{status} · 净空 {1000 * data['clearance'][j]:.1f} 毫米", font=label, fill='#384b57')
            writer.append_data(np.asarray(canvas))


def render_experiment(directory, config, seed, output, font_path):
    rows, summary = read_csv(directory / 'episodes.csv'), read_csv(directory / 'summary.csv')
    comparison(config['scenes'], summary, output / '方法对比.png')
    for i, scene in enumerate(config['scenes'], start=1):
        lookup = {row['方法']: row for row in rows if row['场景'] == scene['name'] and int(row['种子']) == seed}
        entries = []
        for method in METHODS:
            row = lookup[method]
            with np.load(directory / row['原始轨迹'], allow_pickle=False) as data:
                entries.append((row, dict(data)))
        model = scene_model(scene, config, entries[0][1]['site_goal'])
        with mujoco.Renderer(model, width=416, height=320) as renderer:
            render = SceneRender(model, renderer)
            overlay_figure(scene, entries, render, output / f'场景{i}-全身残影.png')
            diagnostics_figure(scene, entries, config, output / f'场景{i}-诊断曲线.png')
            video(scene, entries, render, output / f'场景{i}-五方法对比.mp4', font_path)
        print(scene['name'], '残影、诊断曲线与视频已生成', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=RESULTS / 'pilot')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    output = args.input / 'figures'
    output.mkdir(exist_ok=True)
    config = load_config(args.input / 'frozen_config.yaml')
    seed = config['experiment']['seeds'][0] if args.seed is None else args.seed
    if seed not in config['experiment']['seeds']:
        parser.error('指定种子必须出现在先导评测冻结配置中。')
    with TemporaryDirectory(prefix='mppi-font-') as font_dir:
        render_experiment(args.input, config, seed, output, configure_font(Path(font_dir)))


if __name__ == '__main__':
    main()
