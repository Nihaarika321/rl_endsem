r"""
calibrate_env3d.py  --  choose the environment settings WITHOUT using any learning algorithm.

Why: if the environment were tuned on IPPO's results it would be tuned for IPPO, and MAPPO / QMIX would inherit a
task shaped around a competitor.  So the free design settings are calibrated with fixed, hand-written rules only,
then frozen and used unchanged for all three algorithms.

What it does
  1. One-at-a-time sweep: every free setting is varied around the baseline while all others stay at baseline.
  2. Each setting is scored with three rules (no training):
         random      random steering
         gradient    steer along the sensed chemical gradient only
         centring    gradient + steer away from the wall when close  (ignores the other robots)
  3. QMIX check: the centring rule with its steering snapped to 6, 14 or 26 fixed directions, against continuous.
     If the snapped rule keeps up with the continuous one, discrete actions are viable for QMIX.
  Uses the TRAIN and VALIDATION vessels only; the test vessel (0066) is not used, so the test stays unseen.

Not swept (on purpose): rewards and penalties (rules do not use them; fixed for all algorithms), physical constants,
the equation forms, the regions and the split, the number of robots, the observation.

Useful difficulty range (a guide, not a hard rule):
  random ~0%  |  gradient clearly below centring  |  centring roughly 40-75%  |  some robot-robot collisions left

Outputs in <out>/
    calibration_results.csv / .json    one row per setting x rule
    calibration_sweeps.png             success of each rule against each setting (+ centring collisions)
    calibration_qmix_check.csv         continuous vs 6 / 14 / 26 directions

Stopping and resuming: every finished run is saved at once in <out>/runs/. Run the same command again to continue;
finished runs are loaded, not repeated.  (Changing --episodes starts a separate set of runs.)

Run:  python calibrate_env3d.py --regions D:\VMR\regions --out D:\VMR\results\calibration --workers 4
      python calibrate_env3d.py --regions D:\VMR\regions --out D:\VMR\results\calibration --episodes 8   (more precise)
"""

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASELINE = dict(particle_radius_nm=300.0, flow_speed=1.0, align_time=0.5, decay_length=250.0, source_size=10.0,
                target_scale=1.0, collision_distance=3.0, start_gap=15.0, max_steps=400)

SWEEPS = dict(
    particle_radius_nm=[100.0, 150.0, 200.0, 300.0, 500.0],
    flow_speed=[0.5, 1.0, 1.5, 2.0],
    align_time=[0.25, 0.5, 1.0, 2.0],
    decay_length=[100.0, 250.0, 500.0, 1e9],          # 1e9 = no decay (pure 1/d)
    source_size=[5.0, 10.0, 20.0],
    target_scale=[0.625, 1.0, 1.5],                   # x 0.8 local radius = 0.5, 0.8, 1.2 x local radius
    collision_distance=[1.5, 3.0, 4.5],
    start_gap=[10.0, 15.0, 25.0],
    max_steps=[300, 400, 600],
)
LABELS = dict(particle_radius_nm="robot size (nm)", flow_speed="mean flow speed (per step; swim speed = 3)",
              align_time="steering time B (steps)", decay_length="signal decay length (1e9 = none)",
              source_size="signal source size", target_scale="target patch size (x 0.8 local radius)",
              collision_distance="robot-robot collision distance", start_gap="start gap (single file)",
              max_steps="episode length (steps)")
REASONS = ["success", "agent_collision", "wall_collision", "wrong_branch", "timeout"]
SPLIT = dict(train=["0050", "0052", "0053", "0073"], validation=["0051"])


def directions(n):
    """Fixed steering directions for the QMIX check: 6 axes, 14 = axes + 8 diagonals, 26 = full 3x3x3 neighbourhood."""
    pts = [np.array(p, float) for p in itertools.product((-1, 0, 1), repeat=3) if any(p)]
    nz = lambda p: int(np.count_nonzero(p))
    if n == 6:
        pts = [p for p in pts if nz(p) == 1]
    elif n == 14:
        pts = [p for p in pts if nz(p) in (1, 3)]
    return np.array([p / np.linalg.norm(p) for p in pts])


def make_policy(name, seed):
    from env3d import centring_heuristic, gradient_heuristic
    rng = np.random.default_rng(seed)
    if name == "random":
        return lambda o: rng.uniform(-1, 1, 3)
    if name == "gradient":
        return gradient_heuristic
    if name == "centring":
        return centring_heuristic
    if name.startswith("centring_d"):
        D = directions(int(name.split("_d")[1]))
        return lambda o: D[int(np.argmax(D @ centring_heuristic(o)))]
    raise ValueError(name)


def run_setting(job):
    """Play every (train + validation) experiment `episodes` times with one rule under one setting."""
    import glob
    from env3d import Region, VesselSwarmEnv3D
    files = sorted(glob.glob(os.path.join(job["regions"], "*", "region.npz")))
    keys = SPLIT["train"] + SPLIT["validation"]
    regs = [Region(f) for f in files if any(k in os.path.basename(os.path.dirname(f)) for k in keys)]
    exps = [(r, k) for r in regs for k in range(r.n_targets)]
    env = VesselSwarmEnv3D(exps, n_agents=3, seed=0, **job["env"])
    pol = make_policy(job["policy"], 1)
    cnt, lens = Counter(), []
    for e in range(len(exps)):
        for ep in range(job["episodes"]):
            obs = env.reset(seed=50_000 + 1000 * e + ep, experiment=e)
            while not env.all_done():
                was = list(env.active)
                obs, rew, te, tr, info = env.step([pol(o) if was[i] else np.zeros(3) for i, o in enumerate(obs)])
                for i in range(3):
                    if was[i] and (te[i] or tr[i]):
                        cnt[info[i]["reason"]] += 1
                        lens.append(info[i]["episode_len"])
    n = max(sum(cnt.values()), 1)
    return dict(param=job["param"], value=job["value"], policy=job["policy"], robot_episodes=n,
                **{f"{r}_rate": cnt[r] / n for r in REASONS}, mean_length=float(np.mean(lens)) if lens else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default=r"D:\VMR\regions")
    ap.add_argument("--out", default=r"D:\VMR\results\calibration")
    ap.add_argument("--episodes", type=int, default=5, help="episodes per experiment for every setting and rule")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    jobs, seen = [], set()
    for param, values in SWEEPS.items():
        for v in values:
            env = dict(BASELINE, **{param: v})
            env["max_steps"] = int(env["max_steps"])
            key = json.dumps(env, sort_keys=True)
            for pol in ("random", "gradient", "centring"):
                if (key, pol) in seen and v != BASELINE[param]:
                    continue
                seen.add((key, pol))
                jobs.append(dict(regions=a.regions, env=env, param=param, value=v, policy=pol, episodes=a.episodes))
    base_env = dict(BASELINE, max_steps=int(BASELINE["max_steps"]))
    for pol in ("centring_d6", "centring_d14", "centring_d26"):
        jobs.append(dict(regions=a.regions, env=base_env, param="qmix_check", value=pol, policy=pol, episodes=a.episodes))
    jobs.append(dict(regions=a.regions, env=base_env, param="qmix_check", value="continuous", policy="centring",
                     episodes=a.episodes))

    print(f"{len(jobs)} runs (settings x rules), {a.episodes} episodes per experiment, {a.workers} workers", flush=True)
    # every finished run is saved at once to <out>/runs/, so a stopped calibration resumes where it left off
    run_dir = os.path.join(a.out, "runs")
    os.makedirs(run_dir, exist_ok=True)
    job_file = lambda j: os.path.join(run_dir, "%s__%s__%s__ep%d.json" % (
        j["param"], str(j["value"]).replace(".", "p"), j["policy"], j["episodes"]))
    rows, todo = [], []
    for j in jobs:
        f = job_file(j)
        if os.path.exists(f):
            rows.append(json.load(open(f)))
        else:
            todo.append(j)
    if rows:
        print(f"  {len(rows)} runs already done earlier (loaded), {len(todo)} to go", flush=True)
    t0 = time.time()
    if todo:
        from concurrent.futures import as_completed
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(run_setting, j): j for j in todo}
            for k, fut in enumerate(as_completed(futs)):
                r = fut.result()
                f = job_file(futs[fut])
                json.dump(r, open(f + ".tmp", "w"))
                os.replace(f + ".tmp", f)
                rows.append(r)
                if (k + 1) % 10 == 0 or k + 1 == len(todo):
                    print(f"  {len(rows)}/{len(jobs)} done  ({(time.time() - t0) / 60:.1f} min this session)", flush=True)
    order = {(j["param"], str(j["value"]), j["policy"]): i for i, j in enumerate(jobs)}
    rows.sort(key=lambda r: order.get((r["param"], str(r["value"]), r["policy"]), 1e9))

    with open(os.path.join(a.out, "calibration_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(baseline=BASELINE, sweeps=SWEEPS, episodes=a.episodes, rows=rows),
              open(os.path.join(a.out, "calibration_results.json"), "w"), indent=2)
    q = [r for r in rows if r["param"] == "qmix_check"]
    with open(os.path.join(a.out, "calibration_qmix_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(q[0]))
        w.writeheader()
        w.writerows(q)

    # ---------------------------------------------------------------- figure
    params = list(SWEEPS)
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    col = dict(random="#7f7f7f", gradient="#ff7f0e", centring="#1f77b4")
    for ax, param in zip(axes.ravel(), params):
        sub = [r for r in rows if r["param"] == param]
        vals = SWEEPS[param]
        xs = np.arange(len(vals))
        for pol in ("random", "gradient", "centring"):
            ys = [next((100 * r["success_rate"] for r in sub if r["value"] == v and r["policy"] == pol), np.nan)
                  for v in vals]
            ax.plot(xs, ys, "-o", color=col[pol], lw=2, label=f"{pol}: success")
        yc = [next((100 * r["agent_collision_rate"] for r in sub if r["value"] == v and r["policy"] == "centring"),
                   np.nan) for v in vals]
        ax.plot(xs, yc, "--s", color=col["centring"], alpha=0.6, label="centring: robot collisions")
        ax.axhspan(40, 75, color="#2ca02c", alpha=0.08)
        b = vals.index(BASELINE[param]) if BASELINE[param] in vals else None
        if b is not None:
            ax.axvline(b, color="k", ls=":", lw=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(["none" if v == 1e9 else (f"{v:g}") for v in vals])
        ax.set(title=LABELS[param], ylim=(-2, 102), ylabel="% of robot episodes")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Environment calibration with hand-written rules only (train + validation vessels; dotted = current "
                 "value, green band = useful range for centring)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(a.out, "calibration_sweeps.png"), dpi=130)
    plt.close(fig)

    # ---------------------------------------------------------------- printout
    print(f"\n{'setting':22s} {'value':>8s} | {'random':>6s} {'gradient':>8s} {'centring':>8s} | centring: "
          f"{'agent':>6s} {'wall':>6s} {'timeout':>7s}  in range?")
    for param in params:
        for v in SWEEPS[param]:
            g = {r["policy"]: r for r in rows if r["param"] == param and r["value"] == v}
            if not g:
                continue
            c = g["centring"]
            ok = (g["random"]["success_rate"] < 0.05 and g["gradient"]["success_rate"] < c["success_rate"] - 0.15
                  and 0.40 <= c["success_rate"] <= 0.75 and c["agent_collision_rate"] > 0.05)
            mark = " <- current" if v == BASELINE[param] else ""
            print(f"{param:22s} {('none' if v == 1e9 else f'{v:g}'):>8s} | {100 * g['random']['success_rate']:5.0f}% "
                  f"{100 * g['gradient']['success_rate']:7.0f}% {100 * c['success_rate']:7.0f}% | "
                  f"{100 * c['agent_collision_rate']:13.0f}% {100 * c['wall_collision_rate']:5.0f}% "
                  f"{100 * c['timeout_rate']:6.0f}%   {'yes' if ok else 'no '}{mark}")
        print()
    print("QMIX check (centring rule, baseline settings):")
    for r in q:
        print(f"  {r['value']:>12s}: success {100 * r['success_rate']:5.1f}%, robot collisions "
              f"{100 * r['agent_collision_rate']:5.1f}%, wall {100 * r['wall_collision_rate']:5.1f}%")
    print("\nsaved", os.path.join(a.out, "calibration_results.csv"), ", calibration_sweeps.png, calibration_qmix_check.csv")


if __name__ == "__main__":
    main()
