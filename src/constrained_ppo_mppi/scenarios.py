"""冻结地图、场景结构与确定性几何生成。"""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


@dataclass(frozen=True)
class Config:
    """所有方法共享的控制器参数。sigma0 是标准差，tau 是温度。"""

    horizon: int
    dt: float
    v: float
    substeps: int
    max_iterations: int
    goal_tolerance: float
    sigma0: float
    tau: float
    control_limit: float
    rate_limit: float
    collision_penalty: float
    obstacle_weight: float
    safety_margin: float
    control_weight: float
    goal_track_weight: float
    terminal_goal_weight: float
    ppo_steps: int = 10
    ppo_lr: float = 0.02
    clip_eps: float = 0.2
    final_cov_multiplier: float = 0.25
    vehicle_model: str = "constant-speed"
    acceleration_std: float = 0.5
    acceleration_limit: float = 1.0
    acceleration_rate_limit: float = 0.4
    speed_limit: float = 1.5

    @property
    def accelerated(self):
        return self.vehicle_model == "acceleration"

    @property
    def initial_std(self):
        return (self.sigma0, self.acceleration_std) if self.accelerated else (self.sigma0,)

    @property
    def action_limits(self):
        return (self.control_limit, self.acceleration_limit) if self.accelerated else (self.control_limit,)

    @property
    def action_rate_limits(self):
        return (self.rate_limit, self.acceleration_rate_limit) if self.accelerated else (self.rate_limit,)


@dataclass(frozen=True)
class Scene:
    initial: np.ndarray
    goal: np.ndarray
    centers: np.ndarray
    radii: np.ndarray
    velocities: np.ndarray
    config: Config


def scene_from_record(record):
    initial = np.asarray(record["start"])
    config = Config(**record["config"])
    if not config.accelerated or config.substeps != 1 or config.v != initial[3]:
        raise ValueError("The controller requires the one-substep acceleration model and consistent start speed")
    return Scene(initial[:3], np.asarray(record["goal"]), np.asarray(record["centers"]),
                 np.asarray(record["radii"]), np.asarray(record["velocities"]), config)


def obstacle_centers(scene, time):
    if not scene.velocities.any():
        return np.broadcast_to(scene.centers, (len(time), len(scene.radii), 2)).copy()
    return scene.centers + time[:, None, None] * scene.velocities


REFERENCE = "六圆参考图"
FOREST = "高密直线阻挡随机圆林"
POCKETS = "双级交错非凸阻挡陷阱"
CHICANE = "窄廊连续穿桩障碍道"
CROSSING = "高速多向封锁动态交叉场"
HARD = (FOREST, POCKETS, CHICANE, CROSSING)
SCENES = (REFERENCE, *HARD)
VISION_SEEDS = tuple(range(100, 105))
FORMAL_SEEDS = tuple(range(50))


@lru_cache(maxsize=1)
def frozen_maps():
    return json.loads((CONFIG_DIR / "maps.json").read_text(encoding="utf-8"))


def geometry(start, goal, circles, config, metadata):
    layout = np.asarray(circles, dtype=float)
    velocity = layout[:, 3:5] if layout.shape[1] == 5 else np.zeros_like(layout[:, :2])
    return {"start": [*start, config.v], "goal": list(goal), "centers": layout[:, :2].tolist(),
            "radii": layout[:, 2].tolist(), "velocities": velocity.tolist(), "config": asdict(config),
            "geometry": metadata}


DX = .05
GX, GY = np.meshgrid(np.arange(0., 11.01, DX), np.arange(0., 5.81, DX))
START_CELL, GOAL_CELL = (58, 14), (58, 206)
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])


def forest(seed, config, variant):
    rng = np.random.default_rng(seed)
    start, goal = (.7, 2.9, 0.), (10.3, 2.9)
    for attempt in range(1, 4001):
        count = int(rng.integers(28, 36))
        blocks = 4 if variant == 0 else 5
        x = np.linspace(2.05, 8.85, blocks) + rng.uniform(-.23, .23, blocks)
        radii = rng.uniform(.35, .51, blocks)
        if variant == 1:
            sides = rng.choice((-1., 1.), blocks)
        else:
            sides = rng.choice((-1., 1.)) * (np.array([1., 1., -1., -1.]) if variant == 0
                                            else np.array([1., 1., -1., -1., 1.]))
        y = 2.9 + sides * radii * rng.uniform(.49, .89, blocks)
        centers = np.vstack((np.column_stack((x, y)), rng.uniform([1.45, .24], [9.55, 5.56], (count-blocks, 2))))
        radii = np.r_[radii, rng.uniform(.27, .49, count-blocks)]
        clear = (np.linalg.norm(centers - np.asarray([start[:2], goal])[:, None], axis=-1) - radii).min()
        if clear < .8:
            continue
        nearest = np.full(GX.shape, np.inf)
        for (cx,cy), r in zip(centers, radii):
            nearest = np.minimum(nearest, np.hypot(GX-cx, GY-cy)-r)

        def connected(radius):
            labels, *_ = label(nearest >= radius + DX/2, structure=CROSS)
            return labels[START_CELL] > 0 and labels[START_CELL] == labels[GOAL_CELL]

        if not connected(.34) or connected(.42):
            continue
        lo, hi = .34, .42
        for _ in range(9):
            mid = (lo + hi)/2
            if connected(mid):
                lo = mid
            else:
                hi = mid
        return geometry(start, goal, np.column_stack((centers, radii)), config,
                        {"seed": seed, "attempts": attempt, "circles": count, "straight_blockers":
                         int((np.abs(centers[:, 1]-2.9) < radii).sum()), "endpoint_clearance_m": float(clear),
                         "certified_grid_gap_m": 2*lo, "grid_step_m": DX})
    raise RuntimeError(f"圆林采样未通过几何认证，种子 {seed}")


def pocket(stage, sign, rotation, depth=1.20):
    radius, offset, opening = .44, .30, 1.90
    lo, hi = offset - opening/2 - radius, offset + opening/2 + radius
    mouth, back = -.82, -.82 + depth + radius
    circles = [(x, hi, radius) for x in (mouth, mouth+.76, back-.12)]
    circles += [(x, lo, radius) for x in (mouth+.12, mouth+.88, back)]
    circles += [(back+.06*(y-offset), y, radius) for y in np.linspace(lo+.60, hi-.60, 4)]
    circles += [(mouth+.88, lo-(2*radius+1.04), radius), (back-.12, hi+(2*radius+1.08), radius)]
    raw = np.asarray(circles)
    angle = np.deg2rad(rotation)
    matrix = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    raw[:, :2] = (raw[:, :2] - np.array([0., offset])) @ matrix + [stage, offset]
    raw[:, 1] *= sign
    return raw


def pockets(config, variant):
    spacing, angle = ((7.1, 22.), (7.7, 24.), (8.5, 27.))[variant]
    first, second = 4.68, 4.68+spacing
    circles = np.vstack((pocket(first, 1., angle), pocket(second, -1., angle)))
    return geometry((0.,0.,0.),(second+4.2,0.),circles,replace(config,max_iterations=220),
                    {"pocket_stations_m":[first,second],"lateral_offsets_m":[.30,-.30],
                     "rotations_deg":[angle,-angle],"depths_m":[1.20,1.20],"side_gate_widths_m":[1.04,1.08]})


def chicane(config, variant):
    post_x = np.array([2.35,4.75,7.15,9.55])
    period = 4.8
    amplitude = (.25,.27,.29)[variant]
    wave = 2*np.pi/period
    half, wall_r, post_r = .70, .46, (.30,.33,.35)[variant]

    def line(x):
        y = amplitude*np.cos(wave*(x-post_x[0]))
        slope = -amplitude*wave*np.sin(wave*(x-post_x[0]))
        normal = np.column_stack((-slope, np.ones_like(x))) / np.sqrt(1+slope*slope)[:,None]
        return np.column_stack((x,y)), normal

    x = np.unique(np.r_[np.linspace(-.15,11.8,70), post_x])
    center, normal = line(x)
    walls = np.vstack((center+(half+wall_r)*normal, center-(half+wall_r)*normal))
    circles = np.column_stack((walls,np.full(len(walls),wall_r)))
    sign = np.array([1,-1,1,-1])
    gap = (.83,.805,.785)[variant]
    posts = np.column_stack((post_x, sign*(amplitude+half-gap-post_r), np.full(4,post_r)))
    assert (np.abs(posts[:,1]) < post_r).all()
    for xq, yq, r in posts:
        wall_d = np.linalg.norm(walls - [xq,yq], axis=1).min()
        assert wall_d < wall_r+r
    boundaries = []
    for xq, yq, _ in posts:
        upper = yq < 0
        mid = float(line(np.array([xq]))[0][0,1])
        overlap = np.abs(walls[:,0]-xq)<wall_r
        nearby = walls[overlap]
        span = np.sqrt(wall_r**2 - (nearby[:,0]-xq)**2)
        inner = ((nearby[:,1]-span)[nearby[:,1]>mid].min() if upper else
                 (nearby[:,1]+span)[nearby[:,1]<mid].max())
        boundaries.append(float((inner-yq)* (1 if upper else -1)-post_r))
    assert .78 <= min(boundaries) <= max(boundaries) <= .92
    dy = -amplitude*wave*np.sin(wave*(0.-post_x[0]))
    return geometry((0.,0.,float(np.arctan(dy))),(11.7,0.),
                    np.vstack((circles,posts)),replace(config,v=1.1,speed_limit=1.6),
                    {"wall_normal_width_m":2*half,"post_stations_m":post_x.tolist(),
                     "post_gap_widths_m":boundaries,"post_radius_m":post_r,"centerline_amplitude_m":amplitude,
                     "wall_center_spacing_max_m":float(max(np.linalg.norm(np.diff(side,axis=0),axis=1).max()
                                                          for side in np.split(walls,2))) , "speed_limit_m_s":1.6})


def crossing(config, variant):
    shift = (0., .38, -.27)[variant]
    static = ((2.1,-.80,.52,0,0),(4.48,.29,.44,0,0),(7.10,-.25,.42,0,0),(8.38,1.36,.53,0,0))
    moving = ((3.14,2.40+shift,.38,0,-1.04),(5.95,-3.25-shift,.41,0,.97),
              (13.7+shift, .22,.40,-.94,0),(8.32,4.45+shift,.33,-.29,-.91))
    if variant:
        extra = (7.38,-4.45,.36,-.11,1.05) if variant == 1 else (4.95,-3.05,.36,0.,1.01)
        moving = (*moving, extra)
    return geometry((0.,0.,0.),(10.8,0.),(*static,*moving),config,
                    {"static_circles":len(static),"moving_circles":len(moving),"straight_static_blockers":2,
                     "moving_speeds_m_s":[float(np.hypot(c[3],c[4])) for c in moving],"crossing_offset_m":shift})


BUILDERS = {FOREST: forest, POCKETS: pockets, CHICANE: chicane, CROSSING: crossing}


@lru_cache(maxsize=300)
def build(scene, seed, variant=0):
    reference = frozen_maps()[REFERENCE]["0"]
    if scene == REFERENCE:
        return reference
    config = Config(**reference["config"])
    fn = BUILDERS[scene]
    return fn(seed, config, variant) if scene == FOREST else fn(config, variant)
