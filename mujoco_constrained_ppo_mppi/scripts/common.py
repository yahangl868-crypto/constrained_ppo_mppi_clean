"""评测输出的路径、验收和数据交换工具。"""
import csv
import json
from pathlib import Path

import jax

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def require_cuda():
    devices = jax.devices()
    if not devices or not all('CudaDevice' in repr(device) for device in devices):
        raise RuntimeError(f'需要 JAX CUDA 设备，检测到 {devices}')
    return devices


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as target:
        json.dump(data, target, ensure_ascii=False, indent=2, allow_nan=False)
        target.write('\n')


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'缺少数据 {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as target:
        writer = csv.DictWriter(target, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
