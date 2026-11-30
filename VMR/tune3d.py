r"""
tune3d.py  --  hyperparameter tuning of IPPO, MAPPO or QMIX (--algo) on the 3D vessel task: random search over COMBINATIONS,
two stages.

Stage 1  --trials random combinations (all settings drawn together), each trained --steps1 steps, 1 seed.
         Trial 0 is a reference: for IPPO/MAPPO the screening winner (variants3d.py, V6); for QMIX the standard
         PyMARL QMIX defaults (lr 5e-4, target update 200, epsilon 1 -> 0.05 over 100k steps, batch 256)
         with 5-step returns.
Stage 2  the --top-k best stage-1 trials are retrained --steps2 steps on --seeds2 new seeds; the best mean wins.
Score    mean VALIDATION success (vessel 0051) over the last 3 validation checks of a run.
         The test vessel (0066) is never used here, so the final test stays unseen.
Every trial uses the same environment (set it with --env, e.g. --env target_scale=1.5) and the same training seed in
stage 1, so trials differ only in their hyperparameters.

Search space for IPPO / MAPPO (sampled jointly; ranges informed by the screening):
    lr               log-uniform 1e-4 .. 1.5e-3          gamma        0.99, 0.993, 0.995, 0.997
    gae_lambda       0.90, 0.95, 0.97                    clip_eps     0.1, 0.2, 0.3
    epochs           3, 4, 6, 8                          rollout_len  512, 1024, 2048
    batch_size       128, 256, 512 (<= rollout_len)      ent_start    log-uniform 0.003 .. 0.03 (ent_end = /10)
    hidden           64, 128                             lr_final_frac 1.0, 0.3, 0.1
    log_std_init     -1.0, -0.5
Search space for QMIX (the same budget: same number of trials, steps and seeds):
    lr               log-uniform 1e-4 .. 1e-3            gamma        0.99, 0.993, 0.995, 0.997
    batch_size       128, 256, 512                       buffer_size  50k, 100k, 200k
    target_update    200, 500, 1000 gradient steps       eps_anneal_steps 50k, 100k, 200k
    eps_end          0.02, 0.05, 0.1                     hidden       64, 128
    mixing_embed     32, 64                              train_every  1, 2, 4 env steps per gradient step
    n_step           3, 5, 10 (multi-step return; 1-step QMIX diverged on this task, see qmix3d.py)

Outputs in <out>/
    stage1/trial_<k>/seed_0/, stage2/trial_<k>/seed_<s>/    runs (checkpoints + train_log.json)
    trials_stage1.csv, trials_stage2.csv                   every trial, its settings and scores
    best_config.json                                       the winner, usable as ippo3d.py --config
    tuning_summary.json, tuning_plots.png                  summary and figure

Stopping and resuming: run the same command again; finished trials are skipped and unfinished ones continue.
Run:  python tune3d.py --regions D:\VMR\regions --out D:\VMR\results\tuning_ippo --workers 4 --env target_scale=1.5
      python tune3d.py --regions D:\VMR\regions --out D:\VMR\results\tuning_ippo_shared --workers 4 --env target_scale=1.5 --share
      python tune3d.py --regions D:\VMR\regions --out D:\VMR\results\tuning_mappo --workers 4 --env target_scale=1.5 --algo mappo
      python tune3d.py --regions D:\VMR\regions --out D:\VMR\results\tuning_qmix --workers 4 --env target_scale=1.5 --algo qmix
Then: python ippo3d.py --regions D:\VMR\regions --out D:\VMR\results\ippo --config D:\VMR\results\tuning_ippo\best_config.json
          --seeds 3 --workers 3 --steps 1000000 --eval-every 50000 --env particle_radius_nm=300 --env target_scale=1.5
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

REFERENCE = dict(rollout_len=1024, batch_size=256)          # screening winner V6 (everything else default)
CHOICES = dict(gamma=[0.99, 0.993, 0.995, 0.997], gae_lambda=[0.90, 0.95, 0.97], clip_eps=[0.1, 0.2, 0.3],
               epochs=[3, 4, 6, 8], rollout_len=[512, 1024, 2048], batch_size=[128, 256, 512],
               hidden=[64, 128], lr_final_frac=[1.0, 0.3, 0.1], log_std_init=[-1.0, -0.5])
LOG_RANGES = dict(lr=(1e-4, 1.5e-3), ent_start=(0.003, 0.03))

QMIX_REFERENCE = dict(lr=5e-4, gamma=0.99, batch_size=256, buffer_size=100_000, target_update=200,
                      eps_anneal_steps=100_000, eps_end=0.05, hidden=64, mixing_embed=32, train_every=2,
                      n_step=5)   # PyMARL defaults + 5-step returns
QMIX_CHOICES = dict(gamma=[0.99, 0.993, 0.995, 0.997], batch_size=[128, 256, 512],
                    buffer_size=[50_000, 100_000, 200_000], target_update=[200, 500, 1000],
                    eps_anneal_steps=[50_000, 100_000, 200_000], eps_end=[0.02, 0.05, 0.1], hidden=[64, 128],
                    mixing_embed=[32, 64], train_every=[1, 2, 4], n_step=[3, 5, 10])
QMIX_LOG_RANGES = dict(lr=(1e-4, 1e-3))


def sample_trials(n, seed=0, algo="ippo"):
    if algo == "qmix":
        return sample_qmix_trials(n, seed)
    rng = np.random.default_rng(seed)
    trials = [dict(REFERENCE)]
    while len(trials) < n:
        hp = {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for k, (lo, hi) in LOG_RANGES.items()}
        for k, v in CHOICES.items():
            hp[k] = v[int(rng.integers(len(v)))]
        hp["batch_size"] = min(hp["batch_size"], hp["rollout_len"])
        hp["ent_end"] = hp["ent_start"] / 10
        trials.append(hp)
    return trials


def sample_qmix_trials(n, seed=0):
    rng = np.random.default_rng(seed)
    trials = [dict(QMIX_REFERENCE)]
    while len(trials) < n:
        hp = {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for k, (lo, hi) in QMIX_LOG_RANGES.items()}
        for k, v in QMIX_CHOICES.items():
            hp[k] = v[int(rng.integers(len(v)))]
        trials.append(hp)
    return trials


def run_job(job):
    import torch
    torch.set_num_threads(1)
    from ippo3d import load_split, train_ippo
    train = train_ippo
    if job["hp"].get("algo") == "qmix":
        from qmix3d import train_qmix as train
    t0 = time.time()
    train(job["out_dir"], load_split(job["regions"]), seed=job["seed"], total_steps=job["steps"],
               eval_every=job["eval_every"], eval_episodes=job["eval_episodes"], hp=job["hp"], env_kwargs=job["env"],
               quiet=True)
    return job["label"], time.time() - t0


def score_run(run_dir):
    path = os.path.join(run_dir, "train_log.json")
    if not os.path.exists(path):
        return None
    ev = json.load(open(path))["evals"]
    suc = np.array([e["success_rate"] for e in ev])
    col = np.array([e["agent_collision_rate"] for e in ev])
    k = max(1, min(3, len(ev)))
    return dict(score=float(suc[-k:].mean()), best=float(suc.max()), collision=float(col[-k:].mean()),
                curve_t=[e["timestep"] for e in ev], curve=suc.tolist())


def run_all(jobs, workers):
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for label, sec in ex.map(run_job, jobs):
            print(f"  finished {label}  ({sec / 60:.1f} min)", flush=True)


def write_csv(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default=r"D:\VMR\regions")
    ap.add_argument("--out", default=r"D:\VMR\results\tuning_ippo")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--steps1", type=int, default=300_000)
    ap.add_argument("--steps2", type=int, default=1_000_000)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--seeds2", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--env", action="append", default=[], help="environment setting NAME=VALUE for every trial")
    ap.add_argument("--search-seed", type=int, default=0)
    ap.add_argument("--share", action="store_true", help="parameter sharing in every trial (one network for all robots)")
    ap.add_argument("--algo", default="ippo", choices=["ippo", "mappo", "qmix"],
                    help="algorithm to tune (MAPPO and QMIX share one network by default)")
    a = ap.parse_args()
    env = {k: (int(float(v)) if k == "max_steps" else float(v)) for k, v in (x.split("=", 1) for x in a.env)}
    env.setdefault("particle_radius_nm", 300.0)
    os.makedirs(a.out, exist_ok=True)
    trials = sample_trials(a.trials, a.search_seed, a.algo)
    share = a.share or a.algo in ("mappo", "qmix")
    for t in trials:
        t["algo"] = a.algo
        if share:
            t["share"] = True
    print(f"algorithm: {a.algo.upper()};  parameter sharing:",
          "yes (one network for all robots)" if share else "no (one network per robot)", flush=True)
    REF_LABEL = " (reference QMIX)" if a.algo == "qmix" else " (reference V6)"
    common = dict(regions=a.regions, eval_every=a.eval_every, eval_episodes=a.eval_episodes, env=env)
    print("environment for every trial:", env, flush=True)

    # ---------------- stage 1
    d1 = lambda k: os.path.join(a.out, "stage1", f"trial_{k}", "seed_0")
    todo = [dict(common, label=f"stage 1 trial {k}", out_dir=d1(k), seed=0, steps=a.steps1, hp=hp)
            for k, hp in enumerate(trials) if score_run(d1(k)) is None]
    print(f"stage 1: {len(trials)} trials x {a.steps1:,} steps, {a.workers} at a time  ({len(trials) - len(todo)} "
          f"already done)", flush=True)
    t0 = time.time()
    run_all(todo, a.workers)
    rows1 = []
    for k, hp in enumerate(trials):
        s = score_run(d1(k))
        rows1.append(dict(trial=k, is_reference=(k == 0), **{f"hp_{n}": v for n, v in hp.items()},
                          val_success=s["score"], val_best=s["best"], val_agent_collision=s["collision"]))
    rows1.sort(key=lambda r: -r["val_success"])
    write_csv(os.path.join(a.out, "trials_stage1.csv"), rows1)
    print("\nstage 1 ranking (validation success, mean of last 3 checks):")
    for r in rows1[:min(8, len(rows1))]:
        print(f"  trial {r['trial']:>2}{REF_LABEL if r['is_reference'] else '':15s} {100 * r['val_success']:5.1f}%"
              f"   robot collisions {100 * r['val_agent_collision']:5.1f}%")

    # ---------------- stage 2
    top = [r["trial"] for r in rows1[:a.top_k]]
    seeds = [100 + s for s in range(a.seeds2)]
    d2 = lambda k, s: os.path.join(a.out, "stage2", f"trial_{k}", f"seed_{s}")
    todo = [dict(common, label=f"stage 2 trial {k} seed {s}", out_dir=d2(k, s), seed=s, steps=a.steps2, hp=trials[k])
            for k in top for s in seeds if score_run(d2(k, s)) is None]
    print(f"\nstage 2: trials {top} x seeds {seeds} x {a.steps2:,} steps  ({len(top) * len(seeds) - len(todo)} "
          f"already done)", flush=True)
    run_all(todo, a.workers)
    rows2, curves = [], {}
    for k in top:
        ss = [score_run(d2(k, s)) for s in seeds]
        sc = [x["score"] for x in ss]
        rows2.append(dict(trial=k, is_reference=(k == 0), **{f"hp_{n}": v for n, v in trials[k].items()},
                          val_success_mean=float(np.mean(sc)), val_success_std=float(np.std(sc)),
                          per_seed=json.dumps([round(x, 3) for x in sc]),
                          val_agent_collision_mean=float(np.mean([x["collision"] for x in ss]))))
        curves[k] = ss
    rows2.sort(key=lambda r: -r["val_success_mean"])
    write_csv(os.path.join(a.out, "trials_stage2.csv"), rows2)
    best = rows2[0]
    best_hp = trials[best["trial"]]
    json.dump(dict(hp=best_hp, env=env, selected_by="tune3d.py: random search, stage 2 mean validation success",
                   trial=best["trial"], val_success_mean=best["val_success_mean"],
                   val_success_std=best["val_success_std"]),
              open(os.path.join(a.out, "best_config.json"), "w"), indent=2)
    json.dump(dict(settings=vars(a), env=env, trials=trials, stage1=rows1, stage2=rows2,
                   minutes_this_session=(time.time() - t0) / 60),
              open(os.path.join(a.out, "tuning_summary.json"), "w"), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    xs = np.arange(len(rows1))
    ax[0].bar(xs, [100 * r["val_success"] for r in rows1],
              color=["#d62728" if r["is_reference"] else ("#1f77b4" if r["trial"] in top else "#9ecae1") for r in rows1])
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels([str(r["trial"]) for r in rows1], fontsize=8)
    ax[0].set(title=f"Stage 1: {len(rows1)} trials x {a.steps1:,} steps (red = reference trial 0, dark = promoted)",
              xlabel="trial", ylabel="validation success (%)", ylim=(0, 100))
    cmap = plt.get_cmap("tab10")
    for i, (k, ss) in enumerate(curves.items()):
        for j, x in enumerate(ss):
            ax[1].plot(x["curve_t"], 100 * np.array(x["curve"]), "-o", ms=3, color=cmap(i), alpha=0.8,
                       label=f"trial {k}" if j == 0 else None)
    ax[1].set(title=f"Stage 2: top {len(top)} x {len(seeds)} seeds x {a.steps2:,} steps", xlabel="environment steps",
              ylabel="validation success (%)", ylim=(0, 100))
    ax[1].legend(fontsize=9)
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "tuning_plots.png"), dpi=140)
    plt.close(fig)

    print(f"\nstage 2 result (mean validation success over {len(seeds)} seeds):")
    for r in rows2:
        print(f"  trial {r['trial']:>2}{REF_LABEL if r['is_reference'] else '':15s} "
              f"{100 * r['val_success_mean']:5.1f}% +- {100 * r['val_success_std']:4.1f}%   per seed {r['per_seed']}")
    print(f"\nBEST: trial {best['trial']}  ->  {os.path.join(a.out, 'best_config.json')}")
    print("hyperparameters:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in best_hp.items()})


if __name__ == "__main__":
    main()
