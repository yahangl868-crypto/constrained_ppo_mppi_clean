"""从评测输出独立绘制第三轮汇总、采样云和闭环轨迹。"""
import argparse
import json
import os
from pathlib import Path
from statistics import mean

from run_v3_benchmark import BUDGETS, DEFAULT_OUTPUT, configuration, folder, read_csv, write_json

os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUTPUT.parent / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

from constrained_ppo_mppi.controllers import (ANNEALED, DYNAMIC, FIELD, METHODS, PRIMAL_DUAL, SWITCHING,
                                              draws, method_for, plan_dynamic, time_weights)
from constrained_ppo_mppi.costs_and_ledgers import dynamic_batch, likelihood
from constrained_ppo_mppi.dynamics import relative_clearance
from constrained_ppo_mppi.numba_backend import apply_offset, optimize_compiled, rollouts
from constrained_ppo_mppi.scenarios import (CHICANE, CROSSING, FOREST, HARD, POCKETS, REFERENCE, SCENES,
                                            frozen_maps, obstacle_centers, scene_from_record)


STEMS = ("fig01_sample_efficiency_curves","fig02_pareto_latency_vs_success","fig03_fair_latency_no_clip",
         "fig04_dual_cloud_forest","fig05_dual_cloud_dynamic","fig06_traj_six_circle",
         "fig07_traj_dense_blocking_forest","fig08_traj_dual_staggered_pockets","fig09_traj_narrow_chicane",
         "fig10_traj_highspeed_dynamic_blocking","fig11_low_sample_n256_showcase")
STYLES = dict(zip(METHODS, (("#767b85", ":"), ("#a47316", "-."), ("#945d9b", "--"),
                           ("#5b833b", ":"), ("#0b70cf", "-"), ("#bd3b16", "-"))))
COLLISION = "#bd3029"
SCENE_NAMES = dict(zip(SCENES,("六圆参考图","高密直线阻挡\n随机圆林","双级交错非凸\n阻挡陷阱",
                             "窄廊连续穿桩\n障碍道","高速多向封锁\n动态交叉场")))

GHOST_COLORS = ("#5878a3", "#7d6596", "#398579", "#a36354", "#87794d")
SNAPSHOTS = (1.5, 3., 4.5, 6.)


def save(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(folder / (name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style(name):
    color, linestyle = STYLES[name]
    return {"color": color, "linestyle": linestyle, "lw": 2.2 if name in DYNAMIC else 1.45,
            "alpha": 1. if name in DYNAMIC else .86, "zorder": 7 if name in DYNAMIC else 6}


def obstacles(ax, geometry, time=0., *, arrows=False, buffer=True):
    centers = np.asarray(geometry["centers"])
    velocities = np.asarray(geometry["velocities"])
    positions = centers + time * velocities
    for (x, y), radius, velocity in zip(positions, geometry["radii"], velocities):
        moving = bool(np.any(velocity))
        ax.add_patch(Circle((x, y), radius, facecolor="#596273" if moving else "#363a42",
                            edgecolor="white", lw=.20, alpha=.85, zorder=2))
        if buffer:
            ax.add_patch(Circle((x, y), radius + .24, fill=False, edgecolor="#a8aab0",
                                linestyle="--", lw=.65, alpha=.8, zorder=1))
        if moving and arrows:
            ax.annotate("", xy=(x + velocity[0], y + velocity[1]), xytext=(x, y),
                        arrowprops={"arrowstyle": "-|>", "color": "#fff4b3", "lw": 1.15}, zorder=8)
    ax.set_aspect("equal", adjustable="box")


def landmarks(ax, geometry, *, small=False):
    x, y = geometry["start"][:2]
    gx, gy = geometry["goal"]
    ax.plot(x, y, marker="*", color="#16834b", markeredgecolor="white", ms=8 if small else 13, zorder=10)
    ax.add_patch(Circle((gx, gy), .30, facecolor="#f8dfde", edgecolor=COLLISION, lw=.9, zorder=1))
    ax.plot(gx, gy, marker="o", color=COLLISION, ms=2.6, zorder=9)


def extent(geometry, trajectories, *, margin=.5):
    centers = np.asarray(geometry["centers"])
    radius = np.asarray(geometry["radii"])[:, None]
    positions = [np.asarray([geometry["start"][:2], geometry["goal"]]), centers - radius, centers + radius]
    positions.extend(trace[:, [FIELD["x"], FIELD["y"]]] for _, trace in trajectories.values())
    data = np.vstack(positions)
    return (*(data[:, 0].min() - margin, data[:, 0].max() + margin),
            *(data[:, 1].min() - margin, data[:, 1].max() + margin))


def aligned_positions(geometry, trace, time):
    simulated = np.r_[0., trace[:, FIELD["simulation_time_s"]]]
    if time > simulated[-1] + 1e-8:
        return None
    xy = np.vstack((geometry["start"][:2], trace[:, [FIELD["x"], FIELD["y"]]]))
    return tuple(np.interp(time, simulated, xy[:, column]) for column in range(2))


def trajectory_plot(folder, scene, seed, geometry, trajectories, filename):
    fig = plt.figure(figsize=(13.9, 5.9), layout="constrained")
    grid = fig.add_gridspec(1, 12)
    ax = fig.add_subplot(grid[0, :8])
    legend = fig.add_subplot(grid[0, 8:])
    legend.axis("off")
    obstacles(ax, geometry)
    landmarks(ax, geometry)
    handles, labels = [], []
    for name in METHODS:
        row, trace = trajectories[name]
        xy = np.vstack((geometry["start"][:2], trace[:, [FIELD["x"], FIELD["y"]]]))
        line, = ax.plot(*xy.T, **style(name))
        if row["outcome"] == "碰撞":
            ax.plot(*xy[-1], "x", color=COLLISION, mew=2, ms=7, zorder=11)
        elif row["outcome"] == "超时":
            ax.plot(*xy[-1], "s", color=style(name)["color"], fillstyle="none", mew=1.4, ms=7, zorder=11)
        handles.append(line)
        arrival = f"{float(row['elapsed_s']):.2f} s" if row["outcome"] == "成功" else "—"
        labels.append(f"{name}\n{row['outcome']}"
                      f"   {arrival}   {100 * float(row['min_clearance_m']):.1f} cm")
    legend.legend(handles, labels, loc="center left", fontsize=9, frameon=False, labelspacing=1.1,
                  title="结局 · 到达时间 · 最小净空", alignment="left")
    ax.axis(extent(geometry, trajectories))
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.grid(alpha=.13)
    fig.suptitle(f"{scene} · 种子 {seed}", fontsize=15, fontweight="bold")
    save(fig, folder, filename)


def legend(fig):
    fig.legend(handles=[Line2D([],[],color=STYLES[n][0],ls=STYLES[n][1],lw=2,label=n) for n in METHODS],
               loc="outside lower center",ncol=3,fontsize=9, frameon=False)


def sample_curves(dest, rows):
    correlation = .35 if any(r["correlation"] == .35 for r in rows) else 0.
    scenes = [scene for scene in SCENES if any(r["scene"] == scene and r["correlation"] == correlation for r in rows)]
    if any(scene in HARD for scene in scenes):
        scenes = [scene for scene in scenes if scene in HARD]
    if not scenes:
        return False
    fig, panels = plt.subplots(2, len(scenes), figsize=(max(8., 3.95 * len(scenes)), 7.7),
                               layout="constrained", sharey="row", squeeze=False)
    lookup={(r["scene"],r["method"],r["budget"]):r for r in rows if r["correlation"] == correlation}
    for j,scene in enumerate(scenes):
        for name in METHODS:
            budgets = [n for n in BUDGETS if (scene, name, n) in lookup]
            data = [lookup[scene, name, n] for n in budgets]
            color,line=STYLES[name]
            panels[0,j].plot(budgets,[100*r["success"]/r["episodes"] for r in data],ls=line,color=color,marker="o",ms=4)
            panels[1,j].plot(budgets,[r["median_min_clearance_cm"] for r in data],ls=line,color=color,marker="o",ms=4)
        panels[0,j].set_title(SCENE_NAMES[scene])
        panels[1,j].axhline(0,color="#878787",lw=.7)
        for ax in panels[:,j]:
            ax.set_xticks(BUDGETS)
            ax.grid(alpha=.2)
        panels[1,j].set_xlabel("每轮候选数 N")
    panels[0,0].set_ylabel("成功率（%）")
    panels[0,0].set_ylim(0,104)
    panels[1,0].set_ylabel("最小净空中位数（cm）")
    legend(fig)
    save(fig,dest,STEMS[0])
    return True


def pareto(dest, rows):
    fig,ax=plt.subplots(figsize=(11.5,6),layout="constrained")
    groups = pooling(rows)
    if not groups:
        plt.close(fig)
        return False
    for name in METHODS:
        points=[r for r in groups if r["method"]==name]
        x=[p["mean_step_ms"] for p in points]
        y=[p["success_rate_percent"] for p in points]
        color,line=STYLES[name]
        ax.plot(x,y,color=color,ls=line,marker="o")
        for i,(xp,yp,n) in enumerate(zip(x, y, (p["budget"] for p in points))):
            ax.annotate(str(n),(xp,yp),xytext=(4,3 if name in DYNAMIC else -10),
                        textcoords="offset points",fontsize=7,color=color)
    ordered=sorted(groups,key=lambda r:(r["mean_step_ms"],-r["success"]))
    frontier=[]
    for r in ordered:
        if not frontier or r["success"]>frontier[-1]["success"]:
            frontier.append(r)
    ax.plot([r["mean_step_ms"] for r in frontier],[r["success_rate_percent"] for r in frontier],
            color="#292b31",ls=":",lw=1,alpha=.65,zorder=1)
    ax.set(xlabel="跨四场景平均单步耗时（ms）",ylabel="跨四场景成功率（%）",title="同噪声下的样本预算、耗时和成功率")
    ax.grid(alpha=.2)
    legend(fig)
    save(fig,dest,STEMS[1])
    return True


def timing(dest, rows):
    fig,axes=plt.subplots(2,5,figsize=(16,7.1),layout="constrained")
    tops={}
    for j,scene in enumerate(SCENES):
        data=[next(r for r in rows if (r["scene"],r["correlation"],r["budget"],r["method"])==(scene,.35,768,m))
              for m in METHODS]
        averages=np.asarray([r["mean_step_ms"] for r in data])
        tails=np.asarray([r["p95_step_ms"] for r in data])
        colors=[STYLES[m][0] for m in METHODS]
        inds=np.arange(len(data))
        ax=axes[0,j]
        ax.bar(inds,averages,color=colors,width=.71)
        ax.vlines(inds,np.minimum(averages,tails),np.maximum(averages,tails),color="#303640",lw=1.1)
        ax.hlines(tails,inds-.10,inds+.10,color="#303640",lw=1.1)
        upper = 1.15 * max(tails.max(), averages.max())
        ax.set_ylim(0,upper)
        assert max(averages)<upper
        tops[scene]={"max_p95_ms":float(max(tails)),"axis_top_ms":float(upper)}
        ax.set_title(SCENE_NAMES[scene])
        speed=next(r["mean_step_ms"] for r in data if r["method"]==ANNEALED)/averages
        axes[1,j].bar(inds,speed,color=colors,width=.71)
        axes[1,j].axhline(1.,color="#303640",ls=":",lw=.8)
        for a in axes[:,j]:
            a.set_xticks([])
            a.grid(axis="y",alpha=.19)
    axes[0,0].set_ylabel("单步均值 / P95（ms）")
    axes[1,0].set_ylabel(f"相对{ANNEALED}的加速倍率")
    legend(fig)
    save(fig,dest,STEMS[2])
    return tops


def cloud_plot(dest,path,stem):
    with np.load(path,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    fig,axes=plt.subplots(1,2,figsize=(15.5,6.8),layout="constrained")
    dim=data["samples"]
    low,high=np.quantile(dim.reshape(-1,2),(.005,.995),axis=0)
    low-=.55
    high+=.55
    geometry={"centers":data["centers"][0],"radii":data["radii"],"velocities":data["velocities"]}
    hits=data["hits"]
    for ax,key,name in zip(axes,("switch","dual"),(SWITCHING,PRIMAL_DUAL)):
        obstacles(ax,geometry,arrows=True)
        ax.add_collection(LineCollection(dim[~hits],colors="#75a1bf",lw=.44,alpha=.18,zorder=3))
        ax.add_collection(LineCollection(dim[hits],colors="#d97d85",lw=.47,alpha=.15,zorder=3))
        means=data[key+"_means"]
        clearance=data[key+"_clearance"]*100.
        total=len(means)-2
        selected=(1,2,3,total+1) if key=="switch" else (1,total//2,total)
        ax.plot(*means[0].T,ls="--",lw=1.6,color="#24242c",zorder=6,label=f"初始 · {clearance[0]:+.2f} cm")
        for i,c in zip(selected,("#ce8100","#8267ae","#0071bc","#13876a")):
            if i==total+1:
                label="最终选中"
            elif key=="switch":
                label=f"第 {i} 步 · "+("安全分支" if data["switch_branch"][i-1] else "任务分支")
            else:
                label=f"第 {i} 步 · λ={data['dual_lambda'][i]:.2f}"
            ax.plot(*means[i].T,color=c,lw=2.25,zorder=7,label=f"{label} · {clearance[i]:+.2f} cm")
        ax.scatter(*means[0,0],marker="*",s=52,c="#16834b",zorder=9)
        ax.set(xlim=(low[0], high[0]),ylim=(low[1],high[1]),xlabel="x (m)",ylabel="y (m)",title=name)
        ax.legend(fontsize=8,loc="best",framealpha=.82)
    fig.suptitle(f"{data['scene']} · 同状态同批候选 N={int(data['budget'])} · 种子 {int(data['seed'])} · t={float(data['step'])*.1:.1f} s"
                 f" · 预测碰撞 {sum(hits)}/{len(hits)}",fontsize=13,fontweight="bold")
    save(fig,dest,stem)


def moving_obstacle_ghosts(ax, geometry, time=None):
    centers = np.asarray(geometry["centers"])
    velocities = np.asarray(geometry["velocities"])
    radii = np.asarray(geometry["radii"])
    moving = (velocities != 0.).any(axis=1)
    for pos, radius in zip(centers[~moving], radii[~moving]):
        ax.add_patch(Circle(pos, radius + .24, fill=False, ec="#b3b9c2", ls="--", lw=.66, zorder=1))
        ax.add_patch(Circle(pos, radius, fc="#414750", ec="white", lw=.25, alpha=.88, zorder=2))

    overview = time is None
    current_time = 0. if overview else time
    history = np.arange(.75, 6.01, .75) if overview else time - np.array([1.2, .8, .4])
    opacities = np.linspace(.25, .075, len(history)) if overview else np.array([.08, .13, .20])
    for center, velocity, radius, color in zip(centers[moving], velocities[moving], radii[moving], GHOST_COLORS):
        for stamp, opacity in zip(history, opacities):
            position = center + stamp * velocity
            for multiplier, alpha in ((1.13, opacity * .12), (1.06, opacity * .22), (1., opacity)):
                ax.add_patch(Circle(position, radius * multiplier, fc=color, ec="none", alpha=alpha, zorder=2.2))
        current = center + current_time * velocity
        ax.add_patch(Circle(current, radius + .24, fill=False, ec=color, ls="--", lw=.75, alpha=.52, zorder=2.3))
        ax.add_patch(Circle(current, radius, fc=color, ec=color, lw=1.1,
                            alpha=.62 if overview else .78, zorder=2.5))
        ax.annotate("", current + velocity, xytext=current,
                    arrowprops={"arrowstyle": "-|>", "color": "#fff2ba", "lw": 1.35}, zorder=8)
    ax.set_aspect("equal", adjustable="box")


def crossing_plot(folder, geometry, trajectories, stem):
    fig = plt.figure(figsize=(14.2, 8.4), layout="constrained")
    grid = fig.add_gridspec(2, 12, height_ratios=(2.25, 1.))
    ax = fig.add_subplot(grid[0, :8])
    legend = fig.add_subplot(grid[0, 8:])
    legend.axis("off")
    moving_obstacle_ghosts(ax, geometry)
    landmarks(ax, geometry)
    handles, labels = [], []
    for method in METHODS:
        row, trace = trajectories[method]
        points = np.vstack((geometry["start"][:2], trace[:, [FIELD["x"], FIELD["y"]]]))
        line, = ax.plot(*points.T, **style(method))
        if row["outcome"] == "碰撞":
            ax.plot(*points[-1], "x", color=COLLISION, mew=2, ms=7, zorder=11)
        elif row["outcome"] == "超时":
            ax.plot(*points[-1], "s", color=style(method)["color"], fillstyle="none", mew=1.3, ms=7, zorder=11)
        arrival = f"{float(row['elapsed_s']):.2f} s" if row["outcome"] == "成功" else "—"
        handles.append(line)
        labels.append(f"{method}\n{row['outcome']}   {arrival}   {float(row['min_clearance_cm']):.1f} cm")
    legend.legend(handles, labels, loc="center left", fontsize=8.7, frameon=False, labelspacing=1.02,
                  title="结局 · 到达时间 · 最小净空", alignment="left")
    ax.axis(extent(geometry, trajectories))
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.set_title("深色圆为初始位置，淡色虚影为每隔 0.75 s 的后续位置", loc="left", fontsize=9, color="#536271")
    ax.grid(alpha=.13)
    for index, time in enumerate(SNAPSHOTS):
        panel = fig.add_subplot(grid[1, 3*index:3*index+3])
        moving_obstacle_ghosts(panel, geometry, time)
        landmarks(panel, geometry, small=True)
        for method, (_, trace) in trajectories.items():
            point = aligned_positions(geometry, trace, time)
            if point is not None:
                panel.plot(*point, marker="o", ms=4.8, color=style(method)["color"],
                           mew=.6, mec="white", zorder=10)
        panel.set(xlim=(-.4, 14.2), ylim=(-5., 5.), title=f"t = {time:.1f} s", xlabel="x (m)")
        if index == 0:
            panel.set_ylabel("y (m)")
        else:
            panel.tick_params(labelleft=False)
    fig.suptitle(f"高速多向封锁动态交叉场 · 种子 {next(iter(trajectories.values()))[0]['seed']} · 转向噪声相关系数 0.35", fontsize=15, fontweight="bold")
    save(fig, folder, stem)


def evaluate(scene, seed, step, state, center, settings, budget):
    cfg = scene.config
    limits, std = np.asarray(cfg.action_limits),np.asarray(cfg.initial_std)
    centers = obstacle_centers(scene,(step+np.arange(31))*cfg.dt)
    samples, actions = draws(seed,step,1,budget,center,std,limits,.35)
    states = rollouts(state,actions,cfg.dt,cfg.speed_limit)
    eps = samples.reshape(budget,-1)
    data = {"samples":states[...,:2],"centers":centers,"radii":scene.radii,"velocities":scene.velocities,
            "seed":seed,"step":step,"budget":budget,"initial_state":state,"initial_mean":center,"noise":samples}
    end_clearances = []
    for name,key in ((SWITCHING,"switch"),(PRIMAL_DUAL,"dual")):
        opt = method_for(name, .35, budget, settings).optimization
        task, risk, safety, hits = dynamic_batch(states,actions,centers,scene.radii,scene.goal,
             cfg.safety_margin,cfg.goal_track_weight,cfg.terminal_goal_weight,cfg.control_weight,
             time_weights(opt.gamma,cfg.horizon),opt.critical_clearance,True)
        gain = 1.
        if opt.dual_clearance_scale:
            dx,dy=(state[:2]-centers[0]).T
            distance=max(0.,(np.hypot(dx,dy)-scene.radii).min())
            gain /= 1.+(distance/opt.dual_clearance_scale)**4
        parameters=(opt.learning_rate,opt.safety_temperature,opt.risk_limit,opt.penalty,opt.dual_step*gain,
                    opt.dual_cap,opt.clip,opt.task_temperature)
        selected, diagnostics, offsets = optimize_compiled()(name==SWITCHING,eps,task,risk,safety,opt.steps,parameters,True)
        realized=np.vstack((offsets,selected))
        moves=np.stack([apply_offset(center,std,o,limits,.35) for o in realized])
        means=rollouts(state,moves,cfg.dt,cfg.speed_limit)[...,:2]
        relative=means[:,:,None,:]-centers
        clearance=relative_clearance(relative[:,:-1],relative[:,1:],scene.radii).min(axis=(1,2))
        expected=np.array([likelihood(eps,o,risk)[1] for o in offsets])
        lag=[0.]
        for after in expected[1:]:
            lag.append(min(opt.dual_cap,max(0.,lag[-1]+opt.dual_step*gain*(after-opt.risk_limit))))
        if name==PRIMAL_DUAL:
            np.testing.assert_allclose(lag[-1], diagnostics[2],atol=1.e-10,rtol=1.e-10)
        else:
            assert int((expected[:-1]>opt.risk_limit).sum()) == diagnostics[-1]
        data.update({key+"_means":means,key+"_clearance":clearance,key+"_risk":expected,
                     key+"_branch":expected[:-1]>opt.risk_limit,key+"_lambda":np.asarray(lag),"hits":hits})
        end_clearances.append(clearance[-1])
    a, b = end_clearances
    initial = data["switch_clearance"][0]
    score = (int(initial<0<=a)+int(initial<0<=b), min(a,b)-initial, float(hits.mean()))
    return score,data


def setup_font(path):
    if path:
        font_manager.fontManager.addfont(path)
        font = font_manager.FontProperties(fname=path).get_name()
    else:
        available = {item.name for item in font_manager.fontManager.ttflist}
        preferences = ("Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei",
                       "Noto Sans CJK JP")  # Matplotlib may index only the first face of Ubuntu's Noto TTC.
        font = next((name for name in preferences if name in available), None)
        if font is None:
            raise RuntimeError("找不到中文字体。可安装 Noto Sans CJK，或用 --font 指定中文字体文件。")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "pdf.fonttype": 42,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load_rows(output, matrix):
    rows = []
    for correlation, budget, _ in matrix:
        formal = read_csv(folder(output, "formal", correlation, budget) / "summary.csv")
        serial = folder(output, "serial", correlation, budget) / "summary.csv"
        timings = {(r["scene"], r["method"]): r for r in read_csv(serial)} if serial.is_file() else {}
        for row in formal:
            detail = timings.get((row["scene"], row["method"]))
            data = {**row, "budget": budget, "correlation": correlation, "serial": detail is not None}
            for name in ("episodes", "success", "collision", "timeout"):
                data[name] = int(row[name])
            data["median_min_clearance_cm"] = float(row["median_min_clearance_cm"])
            if detail:
                data.update({key: float(detail[key]) for key in ("mean_step_ms", "p95_step_ms")})
            rows.append(data)
    return rows


def pooling(rows):
    output = []
    for budget in BUDGETS:
        for method in METHODS:
            cases = [r for r in rows if r["scene"] in HARD and r["budget"] == budget and r["correlation"] == .35
                     and r["method"] == method and r["serial"]]
            if len(cases) == len(HARD):
                success = sum(r["success"] for r in cases)
                output.append({"method": method, "budget": budget, "success": success,
                               "success_rate_percent": 100 * success / sum(r["episodes"] for r in cases),
                               "mean_step_ms": mean(r["mean_step_ms"] for r in cases)})
    return output


def episode_rows(output, scene, budget):
    target = folder(output, "formal", .35, budget)
    path = target / "episodes.csv"
    rows = [r for r in read_csv(path) if r["scene"] == scene] if path.is_file() else []
    return target, rows


def choose_seed(rows):
    index = {(int(r["seed"]), r["method"]): r["outcome"] for r in rows}
    seeds = sorted({seed for seed, _ in index})
    return max(seeds, key=lambda seed: (sum(index[seed, m] == "成功" for m in DYNAMIC),
               -sum(index[seed, m] == "成功" for m in METHODS if m not in DYNAMIC), -seed))


def capture_cloud(output, dest, scene_name, stem):
    target, rows = episode_rows(output, scene_name, 768)
    candidates = [r for r in rows if r["method"] == SWITCHING and r["outcome"] == "成功"]
    if not candidates:
        return False
    settings, _ = configuration()
    best = None
    for row in sorted(candidates, key=lambda r: float(r["min_clearance_cm"]))[:8]:
        seed = int(row["seed"])
        scene = scene_from_record(frozen_maps()[scene_name][str(seed)])
        method = method_for(SWITCHING, .35, 768, settings)
        with np.load(target / row["raw_file"], allow_pickle=False) as data:
            trace = data["trace"]
        frames = set(np.argsort(trace[:, FIELD["risk_initial"]])[-16:])
        start = np.append(scene.initial, scene.config.v)
        center = np.zeros((scene.config.horizon, 2))
        limits, std = np.asarray(scene.config.action_limits), np.asarray(scene.config.initial_std)
        for step in range(max(frames) + 1):
            state = start if step == 0 else trace[step - 1, 1:5]
            if step in frames:
                comparison = evaluate(scene, seed, step, state, center, settings, 768)
                if best is None or comparison[0] > best[0]:
                    best = comparison
            centers = obstacle_centers(scene, (step + np.arange(scene.config.horizon + 1)) * scene.config.dt)
            update, _ = plan_dynamic(state, center, scene, method, seed, step, limits, std, centers)
            np.testing.assert_allclose(update[0], trace[step, 5:7], atol=1.e-12, rtol=1.e-12)
            center[:-1] = update[1:]
            center[-1] = 0.
    clouds = output / "clouds"
    clouds.mkdir(exist_ok=True)
    path = clouds / f"{stem}.npz"
    np.savez_compressed(path, scene=scene_name, **best[1])
    cloud_plot(dest, path, stem)
    return True


def draw(output, font):
    setup_font(font)
    manifest = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    matrix = manifest["matrix"]
    rows = load_rows(output, matrix)
    if not manifest["serial_episodes"]:
        for row in rows:
            row["serial"] = False
    dest = output / "figures"
    dest.mkdir(exist_ok=True)
    generated = []
    if sample_curves(dest, rows):
        generated.append(STEMS[0])
    if pareto(dest, rows):
        generated.append(STEMS[1])
    expected = {(scene, name) for scene in SCENES for name in METHODS}
    measured = {(r["scene"], r["method"]) for r in rows if r["correlation"] == .35 and r["budget"] == 768 and r["serial"]}
    metadata = {"figures": generated, "trajectories": {}}
    if measured == expected:
        metadata["timing_axis_limits"] = timing(dest, rows)
        generated.append(STEMS[2])
    present = {(budget, scene) for rho, budget, scenes in matrix if rho == .35 for scene in scenes}
    for scene, stem in zip((FOREST, CROSSING), STEMS[3:5]):
        if (768, scene) in present and capture_cloud(output, dest, scene, stem):
            generated.append(stem)
    cases = ((REFERENCE, 768), (FOREST, 768), (POCKETS, 768), (CHICANE, 768), (CROSSING, 768), (POCKETS, 256))
    for stem, (scene, budget) in zip(STEMS[5:], cases):
        if (budget, scene) not in present:
            continue
        target, records = episode_rows(output, scene, budget)
        seeds = sorted({int(r["seed"]) for r in records})
        seed = choose_seed(records) if (scene == FOREST or budget == 256) else seeds[0]
        trajectories = {}
        for row in records:
            if int(row["seed"]) == seed:
                with np.load(target / row["raw_file"], allow_pickle=False) as data:
                    trace = data["trace"]
                trajectories[row["method"]] = ({**row, "elapsed_s": row["seconds"],
                    "min_clearance_m": float(row["min_clearance_cm"]) / 100.}, trace)
        geometry = frozen_maps()[scene][str(seed)]
        if scene == CROSSING:
            crossing_plot(dest, geometry, trajectories, stem)
        else:
            trajectory_plot(dest, scene, seed, geometry, trajectories, stem)
        metadata["trajectories"][stem] = {"scene": scene, "seed": seed, "budget": budget,
                   "outcomes": {name: row[0]["outcome"] for name, row in trajectories.items()}}
        generated.append(stem)
    write_json(dest / "figure_metadata.json", metadata)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--font", type=Path, help="指定可选的中文字体文件")
    args = parser.parse_args()
    generated = draw(args.input.resolve(), args.font)
    print(f"已生成 {len(generated)} 组图表（300 DPI PNG 和 PDF）", flush=True)


if __name__ == "__main__":
    main()
