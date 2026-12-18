"""校验 CUDA、Franka 双预测后端、Skydio MJX 和两种离屏画面。"""
import argparse
import importlib.metadata as packages
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from PIL import Image

from ..envs.franka_avoidance import DEFAULT_CONFIG, FrankaAvoidance, load_config
from ..envs.franka_model import camera_for_franka
from ..envs.quadrotor_bench import QuadrotorBench
from .common import RESULTS, require_cuda, write_csv, write_json


def measure(task, actions, repeats):
    predict = jax.jit(task.rollout_batch)
    state = task.reset(0)
    start = perf_counter()
    outcome = jax.block_until_ready(predict(state, actions))
    warmup = perf_counter() - start
    if not all(np.isfinite(x).all() for x in outcome):
        raise AssertionError('预测状态或净空出现非有限值')
    if not all('CudaDevice' in repr(x.device) for x in outcome):
        raise AssertionError('预测结果未保留在 CUDA 设备上')
    timings = []
    for _ in range(repeats):
        start = perf_counter()
        jax.block_until_ready(predict(state, actions))
        timings.append(perf_counter() - start)
    return outcome, warmup, np.array(timings)


def model_image(task, path, camera):
    task.reset(0)
    options = mujoco.MjvOption()
    options.geomgroup[3:5] = 0
    with mujoco.Renderer(task.model, width=480, height=360) as renderer:
        renderer.update_scene(task.data, camera=camera, scene_option=options)
        frame = renderer.render().copy()
    if frame.shape != (360, 480, 3) or frame.std() < 5:
        raise AssertionError(f'{path.name} 图像为空或尺寸错误')
    Image.fromarray(frame).save(path)


def hardware(devices):
    def shell(*argv):
        return subprocess.check_output(argv, text=True).strip()

    cpu_data = dict(line.split(':', 1) for line in shell('lscpu').splitlines() if ':' in line)
    memory = Path('/proc/meminfo').read_text().splitlines()[0]
    versions = {name: packages.version(name) for name in ('jax', 'jaxlib', 'mujoco', 'mujoco-mjx', 'optax',
                                                        'numpy', 'numba', 'scipy', 'matplotlib', 'pyyaml', 'imageio', 'imageio-ffmpeg')}
    return {'系统': platform.freedesktop_os_release()['PRETTY_NAME'], 'CPU': cpu_data.get('Model name', '').strip(),
            '每插槽物理核心': cpu_data.get('Core(s) per socket', '').strip(), '逻辑核心': os.cpu_count(),
            '内存': memory, '当前分区': shell('df', '-h', str(RESULTS)),
            'GPU': shell('nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'),
            '驱动报告 CUDA': next(line.strip() for line in shell('nvidia-smi').splitlines() if 'CUDA Version' in line),
            '系统 Python': shell('/usr/bin/python3', '--version'), '虚拟环境 Python': platform.python_version(),
            '后端': jax.default_backend(), '设备': list(map(repr, devices)), 'Python 包': versions,
            '离屏渲染': os.environ.get('MUJOCO_GL', ''), '检测字体': shell('fc-match', 'Noto Sans CJK SC')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG, type=Path)
    parser.add_argument('--output', default=RESULTS / 'environment', type=Path)
    parser.add_argument('--batch', nargs='+', default=[64, 256, 1024], type=int)
    parser.add_argument('--horizon', default=12, type=int)
    parser.add_argument('--repeats', default=7, type=int)
    args = parser.parse_args()
    if min(*args.batch, args.horizon, args.repeats) <= 0:
        parser.error('并发规模、时域和重复次数必须为正。')
    devices = require_cuda()
    print(jax.__version__, devices, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    info = hardware(devices)
    write_json(args.output / 'hardware.json', info)
    config = load_config(args.config)
    tasks = [('Franka 批量伺服预测', FrankaAvoidance(config, 0, 'servo')),
             ('Franka 整机 MJX 预测', FrankaAvoidance(config, 0, 'mjx')),
             ('Skydio X2 MJX 预测', QuadrotorBench())]
    model_image(tasks[0][1], args.output / 'franka_egl.png', camera_for_franka())
    model_image(tasks[2][1], args.output / 'skydio_egl.png', 'track')
    rows, traces = [], {}
    for label, task in tasks:
        state = task.reset(0)
        nominal = np.asarray(task.nominal_action(state))
        for batch in args.batch:
            rng = np.random.default_rng(3109)
            profile = rng.normal(0, 0.11, (batch, args.horizon, nominal.size)).astype(np.float32)
            actions = jnp.asarray(np.clip(nominal + profile, task.action_low, task.action_high))
            output, warmup, times = measure(task, actions, args.repeats)
            median = float(np.median(times))
            rows.append({'预测方式': label, '并发轨迹': batch, '控制步': args.horizon, '每控制步物理子步': task.substeps,
                         '首轮耗时（秒）': round(warmup, 5), '热运行 P50（毫秒）': round(median * 1000, 5),
                         '热运行 P95（毫秒）': round(float(np.percentile(times, 95)) * 1000, 5),
                         '预测控制步每秒': round(batch * args.horizon / median, 2)})
            print(label, batch, f'{median * 1000:.3f} 毫秒', flush=True)
            if batch == args.batch[0] and isinstance(task, FrankaAvoidance):
                traces[label] = np.asarray(output.qpos[:8])
                truth = []
                for sequence in np.asarray(actions[:8]):
                    task.reset(0)
                    movie = []
                    for command in sequence:
                        task.step_true(command)
                        movie.append(task.data.qpos.copy())
                    truth.append(movie)
                traces['MuJoCo 原生执行'] = np.asarray(truth)
        jax.clear_caches()
    write_csv(args.output / 'speed.csv', rows)
    reference = traces.pop('MuJoCo 原生执行')
    errors = {label: float(np.sqrt(np.mean((q - reference)**2))) for label, q in traces.items()}
    write_json(args.output / 'rollout_accuracy.json', {'预测关节角 RMSE（弧度）': errors,
                                                     '轨迹数': len(reference), '控制步': args.horizon})


if __name__ == '__main__':
    main()
