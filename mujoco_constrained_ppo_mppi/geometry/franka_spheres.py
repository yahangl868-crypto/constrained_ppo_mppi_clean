"""将官方碰撞凸包切为凸胞，以整胞包含证书拟合 Panda 球体。"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from ..envs.franka_model import BODY_NAMES, PANDA, geom_vertices


@dataclass(frozen=True)
class Cell:
    points: np.ndarray
    sides: tuple
    center: np.ndarray
    radius: float


@dataclass(frozen=True)
class SphereModel:
    body: np.ndarray
    centers: np.ndarray
    radii: np.ndarray
    body_pairs: tuple
    base_box: np.ndarray
    reports: tuple


def enclosing_ball(points):
    origin = points.mean(axis=0)
    length = np.max(np.linalg.norm(points - origin, axis=1))
    local = (points - origin) / length

    def slack(x):
        return x[3] - np.sum((local - x[:3])**2, axis=1)

    def jacobian(x):
        return np.column_stack((2 * (local - x[:3]), np.ones(len(local))))

    answer = minimize(lambda x: x[3], [0., 0., 0., 1.], jac=lambda x: np.array([0., 0., 0., 1.]),
                      constraints={'type': 'ineq', 'fun': slack, 'jac': jacobian}, method='SLSQP',
                      options={'ftol': 1e-10, 'maxiter': 100})
    center = origin + answer.x[:3] * length
    radius = np.linalg.norm(points - center, axis=1).max() + .00015
    return center, float(radius)


def convex_cell(points):
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    lookup = {index: new for new, index in enumerate(hull.vertices)}
    edges = {tuple(sorted((lookup[i], lookup[j]))) for face in hull.simplices for i, j in combinations(face, 2)}
    center, radius = enclosing_ball(vertices)
    return Cell(vertices, tuple(sorted(edges)), center, radius)


def bisect_cell(cell, axis, split):
    displacement = cell.points @ axis - split
    i, j = np.asarray(cell.sides).T
    crossing = displacement[i] * displacement[j] < -1e-22
    i, j = i[crossing], j[crossing]
    fraction = displacement[i] / (displacement[i] - displacement[j])
    cuts = cell.points[i] + fraction[:, None] * (cell.points[j] - cell.points[i])
    return tuple(convex_cell(np.vstack((cell.points[sign * displacement >= -1e-11], cuts))) for sign in (-1, 1))


def unit_vectors(n=684):
    k = np.arange(n)
    z = 1 - (k + .5) * 2 / n
    phase = np.pi * (3 - np.sqrt(5)) * k
    xy = np.sqrt(1 - z * z)
    return np.vstack((np.column_stack((xy * np.cos(phase), xy * np.sin(phase), z)), np.eye(3), -np.eye(3)))


def overhang(cell, directions, support):
    extension = np.maximum(cell.center @ directions.T + cell.radius - support, 0.)
    return float(np.mean(extension**3))


def refine(cells, directions, support, count):
    while len(cells) < count:
        # 优先缩小当前外包体积最大的凸胞，尝试 PCA 轴及每轴三种切分比例。
        index = int(np.argmax([overhang(cell, directions, support) for cell in cells]))
        cell = cells[index]
        cloud = cell.points - cell.points.mean(axis=0)
        axes = np.linalg.svd(cloud, full_matrices=False)[2]
        proposal = None
        value = np.inf
        for axis in axes:
            positions = cell.points @ axis
            low, high = positions.min(), positions.max()
            for offset in (.37, .5, .63):
                pieces = bisect_cell(cell, axis, low + offset * (high - low))
                costs = [overhang(piece, directions, support) for piece in pieces]
                objective = max(costs) + .25 * sum(costs)
                if objective < value:
                    proposal, value = pieces, objective
        cells[index:index + 1] = proposal
    return cells


def nonadjacent_pairs():
    # 手掌和固定指爪归并到第七轴装配体。基座与肩部三节的结构相交不计自碰。
    return tuple((a, b) for a, b in combinations(range(len(BODY_NAMES)), 2)
                 if min(b, 7) - min(a, 7) >= 3 and not (a == 0 and b <= 3))


@lru_cache(maxsize=1)
def fit_robot():
    official = mujoco.MjModel.from_xml_path(str(PANDA))
    directions = unit_vectors()
    # 固定基座使用原生外物距离及自碰 AABB。link5 保留三个独立凸网格。
    counts = (0, 5, 5, 5, 5, 7, 6, 3, 4, 3, 3)
    body, centers, radii, rows = [], [], [], []
    for index, (name, count) in enumerate(zip(BODY_NAMES, counts)):
        ids = np.flatnonzero((official.geom_bodyid == official.body(name).id) & (official.geom_group == 3))
        pieces = [geom_vertices(official, i) for i in ids]
        cloud = np.concatenate(pieces)
        if index == 0:
            base_box = np.stack((cloud.min(axis=0), cloud.max(axis=0)))
            continue
        support = (cloud @ directions.T).max(axis=0)
        initial = pieces if name == 'link5' else [cloud]
        cells = refine([convex_cell(part) for part in initial], directions, support, count)
        cell_slack = min(cell.radius - np.linalg.norm(cell.points - cell.center, axis=1).max() for cell in cells)
        sphere_support = np.max(np.array([cell.center @ directions.T + cell.radius for cell in cells]), axis=0)
        extension = sphere_support - support
        if cell_slack < .00014 or np.min(extension) < -1e-9:
            raise AssertionError(f'{name} 球串未覆盖原凸胞')
        body.extend([index] * len(cells))
        centers.extend(cell.center for cell in cells)
        radii.extend(cell.radius for cell in cells)
        rows.append({'连杆': name, '球数': len(cells), '源顶点数': len(cloud), '凸胞最小包含余量毫米': cell_slack * 1000,
                     '方向支撑过包P50毫米': float(np.median(extension) * 1000),
                     '方向支撑过包P95毫米': float(np.percentile(extension, 95) * 1000),
                     '方向支撑过包最大毫米': float(extension.max() * 1000)})
    return SphereModel(np.array(body), np.array(centers), np.array(radii), nonadjacent_pairs(), base_box, tuple(rows))
