r"""
variants3d.py  --  screen several IPPO variants on the 3D vessel task and rank them on the VALIDATION vessel only.

Each variant is one training run (1 seed) with different settings. Variants run in parallel (--workers).
Ranking uses only the validation vessel (0051); the test vessel (0066) is never touched here, so the final test
result stays unbiased.  Afterwards, train the winner with 3 seeds using ippo3d.py.

Note on fairness: the robot-size variants (V1-V3) change the TASK.  Whatever size is chosen here must then be
frozen and used unchanged for MAPPO and QMIX.  The other variants (V4-V8) only change IPPO's hyperparameters.

Outputs in <out>/
    <variant>/seed_0/...           checkpoints and train_log.json of each variant (resumable, like ippo3d.py)
    variants_summary.csv / .json   one row per variant, sorted best first
    variants_validation.png        validation success and robot-collision rate during training, all variants

Run:  python variants3d.py --regions D:\VMR\regions --out D:\VMR\results\variants --workers 4 --env target_scale=1.5
      python variants3d.py --regions D:\VMR\regions --out D:\VMR\results\variants --only V1,V4,V5
      python variants3d.py --regions D:\VMR\regions --out D:\VMR\results\variants --summary-only
Stopping and resuming: run the same command again; finished variants are skipped, unfinished ones continue.
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# name: (description, hyperparameter changes, environment changes). Everything not listed = ippo3d.py defaults,
# single-file release.  Base = V1.
VARIANTS = {
    "V1_base_300nm":       ("base: 300 nm robot, default hyperparameters", {}, dict(particle_radius_nm=300)),
    "V2_200nm":            ("200 nm robot (more rotational noise)", {}, dict(particle_radius_nm=200)),
    "V3_100nm":            ("100 nm robot (physical size, most noise)", {}, dict(particle_radius_nm=100)),
    "V4_lr_1e-3":          ("higher learning rate 1e-3", dict(lr=1e-3), dict(particle_radius_nm=300)),
    "V5_hidden_128":       ("bigger networks, 128 units", dict(hidden=128), dict(particle_radius_nm=300)),
    "V6_long_rollout":     ("rollout 1024, batch 256 (more data per update)", dict(rollout_len=1024, batch_size=256),
                            dict(particle_radius_nm=300)),
    "V7_low_noise_policy": ("less exploration: initial action std 0.37 instead of 0.61",
                            dict(log_std_init=-1.0), dict(particle_radius_nm=300)),
    "V8_gamma_0.995":      ("longer horizon, gamma 0.995", dict(gamma=0.995), dict(particle_radius_nm=300)),
}


def run_variant(job):
    import torch
    torch.set_num_threads(1)
    from ippo3d import load_split, train_ippo
    sets = load_split(job["regions"])
    t0 = time.time()
    train_ippo(job["out_dir"], sets, seed=job["seed"], total_steps=job["steps"], eval_every=job["eval_every"],
               eval_episodes=job["eval_episodes"], hp=job["hp"], env_kwargs=job["env"], quiet=True)
    return job["name"], time.time() - t0


def summarize(out, names, steps):
    rows, curves = [], {}
    for name in names:
        path = os.path.join(out, name, "seed_0", "train_log.json")
        if not os.path.exists(path):
            continue
        log = json.load(open(path))
        ev = log["evals"]
        t = np.array([e["timestep"] for e in ev])
        suc = np.array([e["success_rate"] for e in ev])
        col = np.array([e["agent_collision_rate"] for e in ev])
        wal = np.array([e["wall_collision_rate"] for e in ev])
        ret = np.array([e["mean_return"] for e in ev])
        curves[name] = (t, suc, col)
        k = max(1, min(3, len(ev)))
        reach = [int(tt) for tt, s in zip(t, suc) if s >= 0.30]
        b = int(np.argmax(ret))
        rows.append(dict(
            variant=name, description=VARIANTS[name][0],
            last3_val_success=float(suc[-k:].mean()), best_val_success=float(suc.max()),
            selected_ckpt_val_success=float(suc[b]), selected_ckpt_step=int(t[b]),
            last3_val_agent_collision=float(col[-k:].mean()), last3_val_wall_collision=float(wal[-k:].mean()),
            last3_val_return=float(ret[-k:].mean()),
            steps_to_30pct_val_success=reach[0] if reach else None,
            train_minutes=round(log["timing"].get("train_seconds", float("nan")) / 60, 1),
            steps_done=int(log["timing"].get("total_env_steps", t[-1] if len(t) else 0)),
            hp_changes=json.dumps(VARIANTS[name][1]), env_changes=json.dumps(VARIANTS[name][2])))
    rows.sort(key=lambda r: (-r["last3_val_success"], -r["last3_val_return"]))
    if not rows:
        print("no finished variants yet")
        return
    with open(os.path.join(out, "variants_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(os.path.join(out, "variants_summary.json"), "w"), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    cmap = plt.get_cmap("tab10")
    for i, (name, (t, suc, col)) in enumerate(sorted(curves.items())):
        ax[0].plot(t, 100 * suc, "-o", ms=3, color=cmap(i % 10), label=name)
        ax[1].plot(t, 100 * col, "-o", ms=3, color=cmap(i % 10), label=name)
    ax[0].set(title="Validation success (vessel 0051)", xlabel="environment steps", ylabel="success (%)", ylim=(0, 100))
    ax[1].set(title="Validation robot-robot collisions", xlabel="environment steps", ylabel="agent collision (%)",
              ylim=(0, 100))
    for x in ax:
        x.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("IPPO variant screening, 1 seed each (ranked on validation only, test vessel untouched)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "variants_validation.png"), dpi=140)
    plt.close(fig)

    print(f"\n{'rank':4s} {'variant':22s} {'val success':>11s} {'best':>6s} {'agent coll':>10s} {'wall':>6s} "
          f"{'to 30%':>9s} {'min':>6s}")
    for i, r in enumerate(rows):
        to30 = f"{r['steps_to_30pct_val_success'] // 1000}k" if r["steps_to_30pct_val_success"] else "never"
        print(f"{i + 1:<4d} {r['variant']:22s} {100 * r['last3_val_success']:10.1f}% {100 * r['best_val_success']:5.0f}% "
              f"{100 * r['last3_val_agent_collision']:9.1f}% {100 * r['last3_val_wall_collision']:5.1f}% {to30:>9s} "
              f"{r['train_minutes']:6.1f}")
    print("\nval success = mean of the last 3 validation checks.  Saved:", os.path.join(out, "variants_summary.csv"),
          "and variants_validation.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default=r"D:\VMR\regions")
    ap.add_argument("--out", default=r"D:\VMR\results\variants")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--eval-episodes", type=int, default=8, help="validation episodes per experiment at each check")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--only", default=None, help="comma-separated variant names or prefixes, e.g. V1,V4")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--env", action="append", default=[], help="environment setting for ALL variants, NAME=VALUE, "
                    "e.g. --env target_scale=1.5 (a variant's own setting, such as robot size in V2/V3, still wins)")
    a = ap.parse_args()
    common_env = {k: (int(float(v)) if k == "max_steps" else float(v)) for k, v in (x.split("=", 1) for x in a.env)}
    names = list(VARIANTS)
    if a.only:
        keys = [k.strip() for k in a.only.split(",")]
        names = [n for n in names if any(n == k or n.startswith(k + "_") for k in keys)]
    if not a.summary_only:
        os.makedirs(a.out, exist_ok=True)
        jobs = [dict(name=n, regions=a.regions, out_dir=os.path.join(a.out, n, "seed_0"), seed=0, steps=a.steps,
                     eval_every=a.eval_every, eval_episodes=a.eval_episodes, hp=VARIANTS[n][1],
                     env=dict(common_env, **VARIANTS[n][2]))
                for n in names]
        print("environment settings for all variants:", common_env or "defaults", flush=True)
        print(f"{len(jobs)} variants x {a.steps:,} steps, {a.workers} at a time. Progress is saved at every validation "
              f"check; rerun the same command to resume.", flush=True)
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
            for name, sec in ex.map(run_variant, jobs):
                print(f"  finished {name}  ({sec / 60:.1f} min)", flush=True)
    summarize(a.out, names, a.steps)


if __name__ == "__main__":
    main()
