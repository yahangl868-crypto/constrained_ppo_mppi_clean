"""第三轮定稿高压与低样本效率评测。"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "v3"
sys.path.insert(0, str(ROOT / "src"))
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from constrained_ppo_mppi.controllers import ANNEALED, FIELD, METHODS, STEP_FIELDS, method_for, run_episode
from constrained_ppo_mppi.scenarios import CONFIG_DIR, FORMAL_SEEDS, HARD, SCENES, frozen_maps, scene_from_record

BUDGETS = (128, 256, 512, 768)
MATRIX = [(.35, n, SCENES if n == 768 else HARD) for n in reversed(BUDGETS)] + [(0., n, HARD) for n in (256, 768)]


@lru_cache(maxsize=1)
def configuration():
    config_path = CONFIG_DIR / "default_v3_frozen.json"
    config_bytes = config_path.read_bytes()
    settings = json.loads(config_bytes)
    map_digest = sha256((CONFIG_DIR / "maps.json").read_bytes()).hexdigest()
    if settings["maps_sha256"] != map_digest:
        raise ValueError("冻结地图的 SHA-256 校验失败")
    code = b"".join(path.read_bytes() for path in sorted((ROOT / "src" / "constrained_ppo_mppi").glob("*.py")))
    return settings, sha256(config_bytes + code).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def folder(output, kind, correlation, budget):
    return output / kind / f"{round(100 * correlation):02d}" / str(budget)


def play(scene, name, seed, correlation, budget):
    settings, _ = configuration()
    record = frozen_maps()[scene][str(seed)]
    return run_episode(scene_from_record(record), method_for(name, correlation, budget, settings), seed)


def job_runner(job):
    target, scene, name, seed, correlation, budget, resume = job
    tag = f"{SCENES.index(scene)}_{METHODS.index(name)}_{seed:02d}.npz"
    path = target / "raw" / tag
    _, stamp = configuration()
    if resume and path.exists():
        with np.load(path, allow_pickle=False) as data:
            if "stamp" in data and str(data["stamp"]) == stamp:
                return scene, name, seed, str(data["outcome"]), data["trace"], tag
    outcome, trace = play(scene, name, seed, correlation, budget)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, outcome=outcome, trace=trace, stamp=stamp)
    tmp.replace(path)
    return scene, name, seed, outcome, trace, tag


def measure(output, kind, scenes, seeds, correlation, budget, pool=None):
    target = folder(output, kind, correlation, budget)
    (target / "raw").mkdir(parents=True, exist_ok=True)
    jobs = [(target, scene, name, seed, correlation, budget, kind == "formal")
            for scene in scenes for seed in seeds for name in (METHODS if seed % 2 == 0 else METHODS[::-1])]
    if kind == "serial":
        for scene in scenes:
            for name in METHODS:
                play(scene, name, seeds[0], correlation, budget)
    outputs = map(job_runner, jobs) if pool is None else pool.map(job_runner, jobs, chunksize=3)
    episodes, groups = [], defaultdict(list)
    for scene, name, seed, outcome, trace, tag in outputs:
        clearance = trace[:, FIELD["clearance_m"]].min()
        assert (clearance < 0.) == (outcome == "碰撞")
        row = {"scene": scene, "method": name, "seed": seed, "outcome": outcome,
               "seconds": trace[-1, FIELD["simulation_time_s"]], "min_clearance_cm": 100 * clearance,
               "steps": len(trace), "raw_file": "raw/" + tag}
        episodes.append(row)
        groups[scene, name].append((row, trace[:, FIELD["time_ms"]]))
    summaries = []
    for (scene, name), entries in groups.items():
        rows, times = zip(*entries)
        times = np.concatenate(times)
        counts = Counter(row["outcome"] for row in rows)
        arrivals = [row["seconds"] for row in rows if row["outcome"] == "成功"]
        summaries.append({"scene": scene, "method": name, "budget": budget, "correlation": correlation,
                          "episodes": len(rows), "rollouts": budget * (3 if name == ANNEALED else 1),
                          "success": counts["成功"], "collision": counts["碰撞"], "timeout": counts["超时"],
                          "mean_arrival_s": np.mean(arrivals) if arrivals else np.nan,
                          "median_min_clearance_cm": np.median([row["min_clearance_cm"] for row in rows]),
                          "mean_step_ms": times.mean(), "p95_step_ms": np.percentile(times, 95)})
    write_csv(target / "episodes.csv", episodes)
    write_csv(target / "summary.csv", summaries)
    print(f"{'正式评测' if kind == 'formal' else '串行计时'}  N={budget}  相关系数={correlation:g}  {len(episodes)} 局", flush=True)
    return len(episodes)


def read_seeds(text):
    try:
        start, end = text.split(":") if ":" in text else (text, text)
        first, last = int(start), int(end)
        if first not in FORMAL_SEEDS or last not in FORMAL_SEEDS or first > last:
            raise ValueError
        return tuple(range(first, last + 1))
    except ValueError as error:
        raise argparse.ArgumentTypeError("种子必须在 0–49 内，范围格式为 0:4，两端均包含") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=BUDGETS, action="append", help="可重复指定每轮候选数")
    parser.add_argument("--scene", choices=SCENES, action="append", help="可重复指定正式矩阵中的场景")
    parser.add_argument("--seeds", type=read_seeds, default=FORMAL_SEEDS)
    parser.add_argument("--correlation", type=float, choices=(.35, 0.))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-serial", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    matrix = [(rho, n, tuple(s for s in scenes if not args.scene or s in args.scene))
              for rho, n, scenes in MATRIX if (not args.budget or n in args.budget)
              and (args.correlation is None or rho == args.correlation)]
    matrix = [(rho, n, scenes) for rho, n, scenes in matrix if scenes]
    if args.workers < 1 or not matrix:
        parser.error("工作进程必须为正数，筛选结果必须包含至少一组正式场景")
    output = args.output.resolve()
    settings, stamp = configuration()
    if args.workers == 1:
        formal = sum(measure(output, "formal", scenes, args.seeds, rho, n) for rho, n, scenes in matrix)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            formal = sum(measure(output, "formal", scenes, args.seeds, rho, n, pool) for rho, n, scenes in matrix)
    serial = 0 if args.skip_serial else sum(measure(output, "serial", scenes, args.seeds[:5], rho, n)
                                            for rho, n, scenes in matrix)
    write_json(output / "verification.json", {"formal_episodes": formal, "serial_episodes": serial,
               "trace_fields": STEP_FIELDS, "source_signature": stamp, "maps_sha256": settings["maps_sha256"],
               "matrix": matrix, "seeds": args.seeds, "workers": args.workers, "blas_threads": 1})


if __name__ == "__main__":
    main()
