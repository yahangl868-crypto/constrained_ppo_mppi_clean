"""从正式轨迹制作三张 300 DPI 图和三段同条件闭环视频。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..envs.franka_avoidance import load_config
from ..envs.franka_model import BODY_NAMES
from ..envs.franka_v2_model import build_model, moving_centers
from ..planners import ANNEALED, METHODS, ORDINARY, SWITCHING
from ..planners.v2_constraints import ESS_LAST, RISK_INITIAL, RISK_SELECTED, SAFETY_UPDATES
from .common import write_csv
from .render_overlays import configure_font
from .v2_runner import OUT, read_rows

COLORS = ('#355f88', '#077975', '#b66635', '#775492', '#ac3d51')
MARKS = ('o', 's', '^', 'D', 'P')
SHOW = (ORDINARY, ANNEALED, SWITCHING)


def efficiency(data, target):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout='constrained')
    fig.suptitle('Franka Panda 全身避障 · 低样本预算扫测', fontsize=16, weight='bold')
    budgets = sorted({int(row['单轮预算']) for row in data})
    for method, color, marker in zip(METHODS, COLORS, MARKS):
        rows = sorted((r for r in data if r['方法'] == method), key=lambda r: int(r['单轮预算']))
        for ax, column in zip(axes, ('成功率%', '碰撞率%', '规划P50毫秒')):
            values = [float(row[column]) for row in rows]
            ax.plot(budgets, values, color=color, marker=marker, linewidth=1.8, markersize=5, label=method)
            if column == '规划P50毫秒':
                ax.plot(budgets, [float(row['规划P90毫秒']) for row in rows], ':', color=color, alpha=.66)
    for ax, title in zip(axes, ('跨场景成功率（%）', '跨场景碰撞率（%）', '单步规划耗时（ms）')):
        ax.set_title(title, fontsize=12, weight='bold')
        ax.set_xscale('log', base=2)
        ax.set_xticks(budgets, list(map(str, budgets)))
        ax.set_xlabel('单轮采样预算 N')
        ax.grid(color='#9ba7af', alpha=.25)
    for ax in axes[:2]:
        ax.set_ylim(-3, 103)
        ax.set_yticks(range(0, 101, 20))
    axes[-1].text(.03, .93, '实线 P50 · 点线 P90', transform=axes[-1].transAxes, color='#58636a', fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False, fontsize=9)
    fig.savefig(target, dpi=300, facecolor='white')
    plt.close(fig)


def choose_representatives(config, rows):
    by = {(r['场景'], int(r['单轮预算']), int(r['种子']), r['方法']): r for r in rows}
    candidates = []
    for item in config['scenes']:
        scene = item['name']
        priority = []
        for n in (64, 128, 256):
            for seed in config['experiment']['seeds']:
                selected = [by[scene, n, seed, m] for m in SHOW]
                first, second, switch = selected
                wins = int(first['结局'] != '成功') + int(second['结局'] != '成功')
                real_gap = float(switch['执行后最小真实净空毫米'])
                score = (int(switch['结局'] == '成功'), wins, int(n in (128, 256)),
                         int(first['结局'] == '碰撞') + int(second['结局'] == '碰撞'), -n,
                         int(float(switch['保命或增广触发控制步占比%']) > 10),
                         -abs(real_gap - 45), -seed)
                priority.append((score, selected))
        candidates.append(max(priority, key=lambda item: item[0])[1])
    return candidates


class Recorder:
    def __init__(self, task, renderer):
        self.task, self.renderer = task, renderer
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [.30, .06, .44]
        self.camera.distance = 1.95
        self.camera.azimuth = 132
        self.camera.elevation = -27
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:5] = 0
        self.dynamic_ids = np.array(task.moving_geom_ids, dtype=int)
        if len(self.dynamic_ids):
            task.model.geom_group[self.dynamic_ids] = 1
            self.camera.elevation = -42
        self.robot_geoms = np.flatnonzero(np.isin(task.model.geom_bodyid, task.robot_ids))

    def scene(self, q, time):
        task = self.task
        task.data.qpos[:] = q
        task.update_mocap(time)
        mujoco.mj_forward(task.model, task.data)
        self.renderer.update_scene(task.data, camera=self.camera, scene_option=self.options)

    def image(self, q, time):
        self.scene(q, time)
        return self.renderer.render().copy()

    def segmented(self, q, time):
        frame = self.image(q, time)
        self.renderer.enable_segmentation_rendering()
        self.scene(q, time)
        segmentation = self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        geom = segmentation[:, :, 0]
        mask = segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        return frame, mask & np.isin(geom, self.robot_geoms), mask & np.isin(geom, self.dynamic_ids)

    def motion_silhouettes(self, q, times):
        groups = self.options.geomgroup.copy()
        self.options.geomgroup[:] = 0
        self.options.geomgroup[1] = 1
        silhouettes = []
        for index in np.unique(np.linspace(0, len(q) - 1, 9, dtype=int)):
            _, _, ball = self.segmented(q[index], times[index])
            silhouettes.append(ball)
        self.options.geomgroup[:] = groups
        return silhouettes

    def overlay(self, trace, tint):
        q, times = trace['qpos'], trace['physical_time']
        full, robot, dynamic = self.segmented(q[0], times[0])
        self.options.geomgroup[1:3] = 0
        canvas = self.image(q[0], times[0]).astype(np.float32)
        self.options.geomgroup[1:3] = 1
        foreground = robot | dynamic
        canvas[~foreground] = full[~foreground]
        hue = 255 * np.asarray(matplotlib.colors.to_rgb(tint))
        for index in np.unique(np.linspace(0, len(q)-1, 8, dtype=int)):
            rgb, arm, _ = self.segmented(q[index], times[index])
            fraction = index / max(1, len(q)-1)
            opacity = 1 if index == len(q)-1 else .22 + .30 * fraction
            canvas[arm] = opacity * (.82 * rgb[arm] + .18 * hue) + (1 - opacity) * canvas[arm]
        if len(self.dynamic_ids):
            # 用同相机的障碍分割层标注真实投影，墙后的时序球轮廓也可辨认。
            rose = np.array([175, 42, 105])
            for silhouette in self.motion_silhouettes(q, times):
                canvas[silhouette] = .32 * rose + .68 * canvas[silhouette]
        return np.clip(canvas, 0, 255).astype(np.uint8)


def read_traces(output, selected):
    traces = []
    for row in selected:
        with np.load(output / row['轨迹'], allow_pickle=False) as data:
            traces.append((row, dict(data)))
    return traces


class RenderModel:
    def __init__(self, scene, physics):
        self.model, _ = build_model(scene, physics)
        self.data = mujoco.MjData(self.model)
        self.model.geom('目标').pos[:] = scene['goal_site']
        self.robot_ids = [self.model.body(name).id for name in BODY_NAMES]
        self.moving_geom_ids, self.mocap, buffers = [], [], []
        for i, obstacle in enumerate(scene['obstacles']):
            if 'motion' in obstacle:
                motion = obstacle['motion']
                direction = np.asarray(motion['axis'])
                buffers.append((obstacle['center'], direction / np.linalg.norm(direction), motion['amplitude'],
                                motion['speed'], motion['phase']))
                self.mocap.append(self.model.body(f'往返体{i}').mocapid[0])
                self.moving_geom_ids.append(self.model.geom(f'障碍{i}').id)
        self.motion = tuple(np.asarray(value) for value in zip(*buffers))

    def update_mocap(self, time):
        if self.mocap:
            self.data.mocap_pos[self.mocap] = moving_centers(np.asarray(time), *self.motion, np)


def video(recorder, traces, path, fontfile):
    width, height = 416, 320
    heading = ImageFont.truetype(fontfile, 24)
    label = ImageFont.truetype(fontfile, 17)
    count = max(len(data['qpos']) for _, data in traces)
    dt = float(traces[0][1]['dt'])
    with imageio.get_writer(path, fps=1/dt, codec='libx264', quality=8, macro_block_size=2) as writer:
        for index in range(count):
            frame = Image.new('RGB', (width * 3, height + 100), '#f0f3f6')
            draw = ImageDraw.Draw(frame)
            sample = traces[0][0]
            draw.text((12, 7), f"{sample['场景']} · N={sample['单轮预算']} · 种子 {sample['种子']} · {index*dt:.2f} 秒",
                      font=heading, fill='#1f2c36')
            for i, (row, data) in enumerate(traces):
                j = min(index, len(data['qpos']) - 1)
                x = width * i
                frame.paste(Image.fromarray(recorder.image(data['qpos'][j], data['physical_time'][j])), (x, 45))
                draw.text((x + 10, height + 48), row['方法'], font=label, fill=COLORS[METHODS.index(row['方法'])])
                status = row['结局'] if index >= len(data['qpos']) - 1 else '运行中'
                draw.text((x + 10, height + 70), f"{status} · 全身净空 {data['clearance'][j]*1000:.1f} mm", font=label, fill='#374650')
            writer.append_data(np.asarray(frame))


def overlays(config, rows, output, output_figures, fontfile):
    selected = choose_representatives(config, rows)
    fig, axes = plt.subplots(3, 3, figsize=(13.4, 11.7))
    fig.subplots_adjust(left=.06, right=.981, top=.88, bottom=.08, hspace=.26, wspace=.045)
    fig.suptitle('Franka Panda 全身避障 · 三场景闭环残影', fontsize=17, weight='bold', y=.969)
    fig.text(.5, .928, '由浅到深表示时间推进；粉色半透明轮廓为往返球轨迹，绿球为末端位置目标',
             ha='center', fontsize=9.5, color='#536473')
    videos = output / 'videos'
    videos.mkdir(exist_ok=True)
    scene_index = []
    for i, group in enumerate(selected):
        traces = read_traces(output, group)
        task = RenderModel(config['scenes'][i], config['physics'])
        with mujoco.Renderer(task.model, width=416, height=320) as renderer:
            recorder = Recorder(task, renderer)
            for j, (ax, (row, data)) in enumerate(zip(axes[i], traces)):
                color = COLORS[METHODS.index(row['方法'])]
                ax.imshow(recorder.overlay(data, color))
                ax.set_axis_off()
                if i == 0:
                    ax.set_title(row['方法'], fontsize=11, weight='bold', color=color)
                ax.text(.5, -.038, f"{row['结局']} · {float(row['时长秒']):.2f} s · 净空 {float(row['执行后最小真实净空毫米']):.1f} mm",
                        fontsize=9, transform=ax.transAxes, ha='center', va='top', color='#273740')
                if j == 0:
                    ax.text(.01, .98, f"{row['场景']}\nN={row['单轮预算']}  种子 {row['种子']}", transform=ax.transAxes,
                            va='top', ha='left', fontsize=9, color='#293946', linespacing=1.3,
                            bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8, 'pad': 3})
            video(recorder, traces, videos / f'场景{i + 1}-执行对比.mp4', fontfile)
        scene_index.append(traces[-1])
        print(config['scenes'][i]['name'], '残影与对比视频完成', flush=True)
    fig.savefig(output_figures / 'fig2_franka_v2_overlays_3scenes.png', dpi=300, facecolor='white')
    plt.close(fig)
    write_csv(output / 'tables' / '渲染场景索引.csv', [row for group in selected for row in group])
    return scene_index


def health(records, config, target):
    fig, axes = plt.subplots(4, 3, figsize=(13.8, 9.3), layout='constrained', sharex='col')
    fig.suptitle(f'{SWITCHING} · 高压局内循环健康度', fontsize=16, weight='bold')
    for j, (row, data) in enumerate(records):
        time = data['physical_time']
        d = data['diagnostic']
        axes[0, j].set_title(f"{row['场景']}\nN={row['单轮预算']} · 种子 {row['种子']} · {row['结局']}", fontsize=10.5)
        axes[0, j].plot(time, 1000 * data['clearance'], color='#246b8a', linewidth=1.45)
        axes[0, j].axhline(0, color='#535b62', linewidth=.85, linestyle='--')
        axes[1, j].plot(time[:-1], d[:, RISK_INITIAL], color='#7a6e8f', alpha=.68, label='初始风险')
        axes[1, j].plot(time[:-1], d[:, RISK_SELECTED], color='#b04257', label='所选点风险')
        axes[1, j].axhline(config['planner']['switch_risk_limit'], color='#414850', linewidth=1, linestyle='--', label='红线 δ')
        active = d[:, SAFETY_UPDATES]
        k = config['planner']['switch_updates']
        axes[2, j].bar(time[1:], k - active, width=.052, color='#80a4b1', label='任务更新')
        axes[2, j].bar(time[1:], active, width=.052, bottom=k - active, color='#ac3d51', label='安全更新')
        axes[2, j].set_yticks(range(k + 1))
        axes[3, j].plot(time[:-1], d[:, ESS_LAST], color='#356d59', linewidth=1.45)
        axes[3, j].axhline(35, color='#4b555c', linewidth=.8, linestyle=':')
        axes[3, j].set_ylim(0, 104)
        axes[3, j].set_xlabel('真实控制时间（秒）')
    for ax, title in zip(axes[:, 0], ('真实全身净空（mm）', '无量纲风险', '每步内循环次数', '第 K 步 ESS/N（%）')):
        ax.set_ylabel(title)
    for ax in axes.flat:
        ax.grid(alpha=.23)
        ax.set_axisbelow(True)
    for collection in axes[1:3]:
        collection[-1].legend(fontsize=8, loc='upper right', frameon=False)
    fig.savefig(target, dpi=300, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=OUT)
    args = parser.parse_args()
    directory = args.input
    fig = directory / 'figures'
    fig.mkdir(exist_ok=True)
    config = load_config(directory / '运行配置.yaml')
    with TemporaryDirectory(prefix='字体-', dir=directory) as tmp:
        font = configure_font(Path(tmp))
        efficiency(read_rows(directory / 'tables' / 'sweep_summary_by_budget.csv'), fig / 'fig1_sample_efficiency_curves.png')
        index = overlays(config, read_rows(directory / 'episodes.csv'), directory, fig, font)
        health(index, config, fig / 'fig3_v2_inner_health_diagnostics.png')


if __name__ == '__main__':
    main()
