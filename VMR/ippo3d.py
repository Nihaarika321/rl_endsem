r"""
ippo3d.py  --  Independent PPO (IPPO) for the nanorobot swarm in the real 3D vessel regions (env3d.py).

IPPO: every robot learns independently from its OWN observation with its OWN (local) critic; no centralised critic.
Default: no parameter sharing (every robot owns a separate actor, critic and optimiser).
--share: parameter sharing (one actor-critic used by every robot; advantages are computed per robot trajectory and
the data of all robots is pooled for each update).  Still independent learning: the critic sees only local input.  Nothing is hand-coded to avoid walls or other robots: the policy only
receives rewards and penalties (listed in env3d.py) and has to learn avoidance from them.

Split BY VESSEL (a vessel never appears in two sets):
    train        0050, 0052, 0053, 0073     the policy learns here (random target each episode, random rotation)
    validation   0051                       used ONLY to pick the checkpoint
    test         0066                       never seen in training or checkpoint selection

Stopping and resuming: progress is saved to <out>/seed_<k>/resume.pt at every validation check (--eval-every).
Run the SAME command again to continue from the last check; finished seeds are skipped.

Outputs in <out>/seed_<k>/
    agent_<i>.pt          best checkpoint (highest mean validation return)
    final_agent_<i>.pt    last checkpoint
    train_log.json        episodes, PPO updates, validation evaluations, timing, settings
and, after training, in <out>/
    results_by_experiment.csv     every method x vessel x target: how the robot episodes ended
    results_by_split.csv / .json  the same, pooled into train / validation / test
Methods compared on identical evaluation episodes: IPPO, gradient-only rule, gradient + wall-avoidance rule, random.

Run:  python ippo3d.py --regions D:\VMR\regions --out D:\VMR\results\ippo
      python ippo3d.py --regions D:\VMR\regions --out D:\VMR\results\ippo --seeds 1 --steps 60000     (quick test)
      python ippo3d.py --regions D:\VMR\regions --out D:\VMR\results\ippo --evaluate-only              (re-evaluate)
      python ippo3d.py --regions D:\VMR\regions --out D:\VMR\results\ippo --seeds 3 --workers 3        (3 seeds at once)
"""

import argparse
import copy
import csv
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from env3d import Region, VesselSwarmEnv3D, centring_heuristic, gradient_heuristic

SPLIT = dict(train=["0050", "0052", "0053", "0073"], validation=["0051"], test=["0066"])
REASONS = ["success", "agent_collision", "wall_collision", "wrong_branch", "timeout"]

DEFAULT_HP = dict(hidden=64, lr=3e-4, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, epochs=4, batch_size=128,
                  rollout_len=512, ent_start=0.02, ent_end=0.002, value_coef=0.5, max_grad_norm=0.5,
                  lr_final_frac=0.3, log_std_init=-0.5, share=False, algo="ippo")


def resolve_hp(hp=None):
    P = dict(DEFAULT_HP)
    P.update({k: v for k, v in (hp or {}).items() if k in DEFAULT_HP})
    for k in ("hidden", "epochs", "batch_size", "rollout_len"):
        P[k] = int(P[k])
    P["share"] = bool(P["share"])
    P["algo"] = str(P["algo"]).lower()
    if P["algo"] not in ("ippo", "mappo"):
        raise ValueError(f"unknown algo {P['algo']}")
    return P


def central_obs(obs, i, active):
    """MAPPO critic input for robot i: its own observation, the other robots' observations (in robot order, zeros once
    a robot has finished) and the others' still-active flags.  Used ONLY by the critic, ONLY during training."""
    others = [j for j in range(len(obs)) if j != i]
    return np.concatenate([np.asarray(obs[i], np.float32)] + [np.asarray(obs[j], np.float32) for j in others]
                          + [np.array([float(active[j]) for j in others], np.float32)])


def critic_dim_for(P, obs_dim, n_agents):
    return obs_dim * n_agents + (n_agents - 1) if P["algo"] == "mappo" else obs_dim


# ------------------------------------------------------------------ data split
def load_split(regions_dir, split=SPLIT):
    """{set name: list of (Region, target index)} and the list of experiment labels."""
    files = sorted(glob.glob(os.path.join(regions_dir, "*", "region.npz")))
    if not files:
        raise SystemExit(f"no region.npz found under {regions_dir}")
    regs = [Region(f) for f in files]
    out = {}
    for name, keys in split.items():
        out[name] = [(r, k) for r in regs if any(key in r.model for key in keys) for k in range(r.n_targets)]
        if not out[name]:
            raise SystemExit(f"no vessel found for the {name} set ({keys})")
    return out


# ------------------------------------------------------------------ networks
def mlp(inp, out, hidden=64):
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs. Tanh-squashed Gaussian policy; the log-probability includes the tanh Jacobian.
    IPPO: the critic gets the robot's own observation.  MAPPO: the critic gets the central input (critic_dim); the
    actor always gets only the robot's own observation."""

    def __init__(self, obs_dim, action_dim, hidden=64, log_std_init=-0.5, critic_dim=None):
        super().__init__()
        self.actor = mlp(obs_dim, action_dim, hidden)
        self.critic = mlp(critic_dim or obs_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.zeros(action_dim) + log_std_init)

    def value(self, cobs):
        return self.critic(cobs).squeeze(-1)

    def forward(self, obs, cobs=None):
        mean = self.actor(obs)
        return mean, torch.exp(self.log_std).expand_as(mean), self.value(obs if cobs is None else cobs)

    def act(self, obs, cobs=None):
        mean, std, value = self.forward(obs, cobs)
        z = Normal(mean, std).sample()
        a = torch.tanh(z)
        logp = Normal(mean, std).log_prob(z).sum(-1) - torch.log(1 - a.pow(2) + 1e-6).sum(-1)
        return a, logp, value

    def evaluate(self, obs, action, cobs=None):
        mean, std, value = self.forward(obs, cobs)
        a = torch.clamp(action, -1 + 1e-6, 1 - 1e-6)
        z = torch.atanh(a)
        dist = Normal(mean, std)
        return dist.log_prob(z).sum(-1) - torch.log(1 - a.pow(2) + 1e-6).sum(-1), dist.entropy().sum(-1), value

    @torch.no_grad()
    def deterministic(self, obs):
        return torch.tanh(self.actor(obs))


# ----------------------------------------------------------------------- PPO
def gae(rewards, values, dones, next_value, gamma, lam):
    n = len(rewards)
    adv, deltas, last = np.zeros(n, np.float32), np.zeros(n, np.float32), 0.0
    ext = list(values) + [next_value]
    for t in reversed(range(n)):
        mask = 1.0 - float(dones[t])
        deltas[t] = rewards[t] + gamma * ext[t + 1] * mask - ext[t]
        last = deltas[t] + gamma * lam * mask * last
        adv[t] = last
    return adv, adv + np.asarray(values, np.float32), deltas


def ppo_update(net, opt, bufs_nv, ret_stats, rng, P, entropy_coef):
    """PPO update of one network.  bufs_nv = list of (buffer, bootstrap value): one buffer without parameter sharing,
    one per robot with sharing (advantages are computed per robot trajectory, then the data is pooled)."""
    obs = torch.as_tensor(np.concatenate([np.array(b["obs"]) for b, _ in bufs_nv]), dtype=torch.float32)
    act = torch.as_tensor(np.concatenate([np.array(b["act"]) for b, _ in bufs_nv]), dtype=torch.float32)
    old_lp = torch.as_tensor(np.concatenate([np.array(b["logp"]) for b, _ in bufs_nv]), dtype=torch.float32)
    cobs = (torch.as_tensor(np.concatenate([np.array(b["cobs"]) for b, _ in bufs_nv]), dtype=torch.float32)
            if bufs_nv[0][0].get("cobs") else None)
    parts = [gae(b["rew"], b["val"], b["done"], nv, P["gamma"], P["gae_lambda"]) for b, nv in bufs_nv]
    adv = np.concatenate([q[0] for q in parts]).astype(np.float32)
    ret = np.concatenate([q[1] for q in parts]).astype(np.float32)
    deltas = np.concatenate([q[2] for q in parts])
    values_np = np.concatenate([np.asarray(b["val"], np.float32) for b, _ in bufs_nv])
    var_ret = float(np.var(ret))
    explained_var = float(1 - np.var(ret - values_np) / var_ret) if var_ret > 1e-8 else float("nan")

    bm, bc = float(ret.mean()), len(ret)                       # running return std rescales the value LOSS only
    d = bm - ret_stats["mean"]
    tot = ret_stats["count"] + bc
    ret_stats["mean"] += d * bc / tot
    ret_stats["var"] = (ret_stats["var"] * ret_stats["count"] + float(ret.var()) * bc
                        + d * d * ret_stats["count"] * bc / tot) / tot
    ret_stats["count"] = tot
    ret_std = float(np.sqrt(max(ret_stats["var"], 1e-8)))

    adv_t = torch.as_tensor(adv)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    ret_t = torch.as_tensor(ret)
    diag = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")}
    idx = np.arange(len(obs))
    for _ in range(P["epochs"]):
        rng.shuffle(idx)
        for s in range(0, len(idx), P["batch_size"]):
            b = idx[s:s + P["batch_size"]]
            lp, ent, val = net.evaluate(obs[b], act[b], None if cobs is None else cobs[b])
            ratio = torch.exp(lp - old_lp[b])
            pl = -torch.min(ratio * adv_t[b], torch.clamp(ratio, 1 - P["clip_eps"], 1 + P["clip_eps"]) * adv_t[b]).mean()
            vl = (((val - ret_t[b]) / ret_std) ** 2).mean()
            loss = pl + P["value_coef"] * vl - entropy_coef * ent.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), P["max_grad_norm"])
            opt.step()
            with torch.no_grad():
                diag["policy_loss"].append(pl.item())
                diag["value_loss"].append(vl.item())
                diag["entropy"].append(ent.mean().item())
                diag["approx_kl"].append(((ratio - 1) - torch.log(ratio)).mean().item())
                diag["clip_fraction"].append(((ratio - 1).abs() > P["clip_eps"]).float().mean().item())
    out = {k: float(np.mean(v)) for k, v in diag.items()}
    out.update(explained_variance=explained_var, td_abs_error=float(np.mean(np.abs(deltas))),
               policy_std=float(torch.exp(net.log_std.detach()).mean()), entropy_coef=entropy_coef)
    return out


# ------------------------------------------------------------------ evaluation
def ippo_policy(nets):
    @torch.no_grad()
    def act(i, obs):
        return nets[i].deterministic(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
    return act


def rule_policy(name, seed=0):
    rng = np.random.default_rng(seed)
    if name == "gradient":
        return lambda i, obs: gradient_heuristic(obs)
    if name == "centring":
        return lambda i, obs: centring_heuristic(obs)
    return lambda i, obs: rng.uniform(-1, 1, 3)


def run_eval(act_fn, experiments, episodes, seed_base, env_kwargs=None, n_agents=3):
    """Play `episodes` swarm episodes of every experiment (fixed seeds). One record per robot episode."""
    env = VesselSwarmEnv3D(experiments, n_agents=n_agents, **dict(env_kwargs or {}, random_rotation=False))
    rec = []
    for e, (reg, k) in enumerate(experiments):
        for ep in range(episodes):
            obs = env.reset(seed=seed_base + 1000 * e + ep, experiment=e)
            ret, dmin, guard = [0.0] * n_agents, [np.inf] * n_agents, 0
            while not env.all_done() and guard < env.max_steps + 5:
                guard += 1
                was = list(env.active)
                obs, rew, term, trunc, info = env.step([act_fn(i, obs[i]) if was[i] else np.zeros(3) for i in range(n_agents)])
                for i in range(n_agents):
                    if not was[i]:
                        continue
                    ret[i] += rew[i]
                    if info[i].get("min_agent_distance") is not None:
                        dmin[i] = min(dmin[i], info[i]["min_agent_distance"])
                    if term[i] or trunc[i]:
                        rec.append(dict(model=reg.model, target=k + 1, agent=i, reason=info[i]["reason"], ret=ret[i],
                                        length=info[i]["episode_len"],
                                        min_agent_distance=float(dmin[i]) if np.isfinite(dmin[i]) else None))
    return rec


def summarize(rec):
    n = max(len(rec), 1)
    out = {f"{r}_rate": sum(x["reason"] == r for x in rec) / n for r in REASONS}
    out.update(n=len(rec), mean_return=float(np.mean([x["ret"] for x in rec])) if rec else float("nan"),
               mean_length=float(np.mean([x["length"] for x in rec])) if rec else float("nan"))
    ok = [x["length"] for x in rec if x["reason"] == "success"]
    out["mean_time_to_goal"] = float(np.mean(ok)) if ok else float("nan")
    d = [x["min_agent_distance"] for x in rec if x["min_agent_distance"] is not None]
    out["mean_min_agent_distance"] = float(np.mean(d)) if d else float("nan")
    return out


# ------------------------------------------------------------------ training
def train_ippo(out_dir, sets, seed=0, total_steps=300_000, n_agents=3, eval_every=15_000, eval_episodes=10,
               env_kwargs=None, hp=None, log_every=10, quiet=False, random_rotation=True):
    P = resolve_hp(hp)
    env_kwargs = dict(env_kwargs or {})
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    shuffle_rng = np.random.default_rng(seed + 999)
    env = VesselSwarmEnv3D(sets["train"], n_agents=n_agents, seed=seed, **dict(env_kwargs, random_rotation=random_rotation))
    mappo = P["algo"] == "mappo"
    cdim = critic_dim_for(P, env.obs_dim, n_agents)
    if P["share"]:                      # parameter sharing: ONE actor-critic used by every robot
        shared = ActorCritic(env.obs_dim, env.action_dim, hidden=P["hidden"], log_std_init=P["log_std_init"],
                             critic_dim=cdim)
        shared_opt = optim.Adam(shared.parameters(), lr=P["lr"])          # learning: local observations, local critic)
        shared_rs = dict(mean=0.0, var=1.0, count=1e-4)
        nets, opts, ret_stats = [shared] * n_agents, [shared_opt] * n_agents, [shared_rs] * n_agents
    else:                               # no sharing: one actor-critic per robot
        nets = [ActorCritic(env.obs_dim, env.action_dim, hidden=P["hidden"], log_std_init=P["log_std_init"],
                            critic_dim=cdim) for _ in range(n_agents)]
        opts = [optim.Adam(n.parameters(), lr=P["lr"]) for n in nets]
        ret_stats = [dict(mean=0.0, var=1.0, count=1e-4) for _ in range(n_agents)]
    new_buf = lambda: dict(obs=[], act=[], logp=[], rew=[], val=[], done=[], cobs=[])
    bufs = [new_buf() for _ in range(n_agents)]
    log = dict(config=dict(seed=seed, total_steps=total_steps, n_agents=n_agents, hp=P, env_kwargs=env.config(),
                           split={k: sorted({r.model for r, _ in v}) for k, v in sets.items()},
                           train_random_rotation=random_rotation),
               episodes=[], updates=[], evals=[], timing={})
    obs = env.reset(seed=seed)
    cur_ret, cur_dmin = [0.0] * n_agents, [[] for _ in range(n_agents)]
    steps, rollouts, t_start, next_eval = 0, 0, time.time(), eval_every
    best = dict(score=-1e18, step=0, states=None)
    gamma = P["gamma"]
    ckpt_path = os.path.join(out_dir, "resume.pt")
    if os.path.exists(os.path.join(out_dir, "train_log.json")) and os.path.exists(os.path.join(out_dir, "agent_0.pt")) \
            and not os.path.exists(ckpt_path):
        if not quiet:
            print(f"  [seed {seed}] already finished, skipped", flush=True)
        return None, json.load(open(os.path.join(out_dir, "train_log.json")))
    elapsed_before = 0.0
    if os.path.exists(ckpt_path):                                 # resume an interrupted run
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for n_, o_, sd, osd in zip(nets, opts, ck["nets"], ck["opts"]):
            n_.load_state_dict(sd)
            o_.load_state_dict(osd)
        ret_stats, log, best = ck["ret_stats"], ck["log"], ck["best"]
        steps, rollouts, next_eval, elapsed_before = ck["steps"], ck["rollouts"], ck["next_eval"], ck["elapsed"]
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["np_rng"])
        shuffle_rng.bit_generator.state = ck["shuffle_rng"]
        env._rng.bit_generator.state = ck["env_rng"]
        obs = env.reset()                                         # the interrupted swarm episode is started again
        if not quiet:
            print(f"  [seed {seed}] resumed from step {steps}", flush=True)
    t_start = time.time() - elapsed_before

    def save_checkpoint():
        torch.save(dict(nets=[n_.state_dict() for n_ in nets], opts=[o_.state_dict() for o_ in opts],
                        ret_stats=ret_stats, log=log, best=best, steps=steps, rollouts=rollouts, next_eval=next_eval,
                        elapsed=time.time() - t_start, torch_rng=torch.get_rng_state(), np_rng=np.random.get_state(),
                        shuffle_rng=shuffle_rng.bit_generator.state, env_rng=env._rng.bit_generator.state),
                   ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)                 # never leaves a half-written file

    def do_eval():
        q = summarize(run_eval(ippo_policy(nets), sets["validation"], eval_episodes, 10_000 + seed, env_kwargs, n_agents))
        q["timestep"] = steps
        log["evals"].append(q)
        if q["mean_return"] > best["score"]:
            best.update(score=q["mean_return"], step=steps, states=[copy.deepcopy(n.state_dict()) for n in nets])
        return q

    while steps < total_steps:
        frac = steps / total_steps
        ent_coef = P["ent_start"] + (P["ent_end"] - P["ent_start"]) * frac
        for o_ in opts:
            for g_ in o_.param_groups:
                g_["lr"] = P["lr"] * (1.0 - (1.0 - P["lr_final_frac"]) * frac)
        for _ in range(P["rollout_len"]):
            was = list(env.active)
            acts, lps, vals, cobs_now = [], [], [], [None] * n_agents
            for i in range(n_agents):
                if not was[i]:
                    acts.append(np.zeros(env.action_dim)); lps.append(0.0); vals.append(0.0)
                    continue
                with torch.no_grad():
                    co = central_obs(obs, i, was) if mappo else None
                    a, lp, v = nets[i].act(torch.as_tensor(obs[i], dtype=torch.float32).unsqueeze(0),
                                           None if co is None else torch.as_tensor(co).unsqueeze(0))
                    cobs_now[i] = co
                acts.append(a.squeeze(0).numpy()); lps.append(lp.item()); vals.append(v.item())
            nxt, rew, term, trunc, info = env.step(acts)
            steps += 1
            for i in range(n_agents):
                if not was[i]:
                    continue
                done = term[i] or trunc[i]
                r_buf = rew[i]
                if trunc[i] and info[i].get("final_obs") is not None:     # time limit: bootstrap, not a failure
                    with torch.no_grad():
                        fo = list(nxt)
                        fo[i] = info[i]["final_obs"]
                        cin = central_obs(fo, i, env.active) if mappo else info[i]["final_obs"]
                        r_buf += gamma * nets[i].value(torch.as_tensor(cin, dtype=torch.float32).unsqueeze(0)).item()
                b = bufs[i]
                b["obs"].append(obs[i]); b["act"].append(acts[i]); b["logp"].append(lps[i])
                b["rew"].append(r_buf); b["val"].append(vals[i]); b["done"].append(done)
                if mappo:
                    b["cobs"].append(cobs_now[i])
                cur_ret[i] += rew[i]
                if info[i].get("min_agent_distance") is not None:
                    cur_dmin[i].append(info[i]["min_agent_distance"])
                if done:
                    log["episodes"].append(dict(agent=i, timestep=steps, ret=cur_ret[i], length=info[i]["episode_len"],
                                                reason=info[i]["reason"], model=env.region.model, target=env.k + 1,
                                                min_agent_distance=float(min(cur_dmin[i])) if cur_dmin[i] else None))
                    cur_ret[i], cur_dmin[i] = 0.0, []
            obs = env.reset() if env.all_done() else nxt

        ups, pooled = [], []
        for i in range(n_agents):
            if len(bufs[i]["obs"]) >= 2:
                nv = 0.0
                if env.active[i]:
                    with torch.no_grad():
                        cin = central_obs(obs, i, env.active) if mappo else obs[i]
                        nv = nets[i].value(torch.as_tensor(cin, dtype=torch.float32).unsqueeze(0)).item()
                if P["share"]:
                    pooled.append((bufs[i], nv))
                else:
                    d = ppo_update(nets[i], opts[i], [(bufs[i], nv)], ret_stats[i], shuffle_rng, P, ent_coef)
                    d.update(agent=i, timestep=steps)
                    log["updates"].append(d)
                    ups.append(d)
        if pooled:
            d = ppo_update(nets[0], opts[0], pooled, ret_stats[0], shuffle_rng, P, ent_coef)
            d.update(agent="shared", timestep=steps)
            log["updates"].append(d)
            ups.append(d)
        for i in range(n_agents):
            bufs[i] = new_buf()
        rollouts += 1

        if steps >= next_eval:
            q = do_eval()
            next_eval += eval_every
            save_checkpoint()
            if not quiet:
                print(f"  [seed {seed}] step {steps:>7}  VALIDATION success={q['success_rate']:.2f} "
                      f"agent_coll={q['agent_collision_rate']:.2f} wall={q['wall_collision_rate']:.2f} "
                      f"wrong_branch={q['wrong_branch_rate']:.2f} return={q['mean_return']:.1f}", flush=True)
        if rollouts % log_every == 0 and not quiet and ups:
            recent = log["episodes"][-90:]
            fr = lambda r: np.mean([e["reason"] == r for e in recent]) if recent else float("nan")
            print(f"  [seed {seed}] step {steps:>7}  train(last 90): success={fr('success'):.2f} "
                  f"agent_coll={fr('agent_collision'):.2f} wall={fr('wall_collision'):.2f}  "
                  f"entropy={np.mean([u['entropy'] for u in ups]):.2f}  "
                  f"{steps / (time.time() - t_start):.0f} steps/s", flush=True)

    if not log["evals"] or log["evals"][-1]["timestep"] != steps:
        do_eval()
    wall = time.time() - t_start
    log["timing"] = dict(train_seconds=wall, steps_per_second=steps / wall, total_env_steps=steps)
    for i, n in enumerate(nets):
        torch.save(n.state_dict(), os.path.join(out_dir, f"final_agent_{i}.pt"))
    for i, n in enumerate(nets):
        n.load_state_dict(best["states"][i])
        torch.save(n.state_dict(), os.path.join(out_dir, f"agent_{i}.pt"))
    log["config"]["selected_checkpoint_step"] = best["step"]
    log["config"]["checkpoint_rule"] = "best mean return on the validation vessel (seeds 10000+), never the test vessel"
    with open(os.path.join(out_dir, "train_log.json"), "w") as f:
        json.dump(log, f)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)                                      # finished: the resume file is no longer needed
    return nets, log


def load_nets(run_dir, n_agents=3, obs_dim=17, action_dim=3):
    cfg = json.load(open(os.path.join(run_dir, "train_log.json")))["config"]
    nets = []
    for i in range(n_agents):
        hpc = resolve_hp(cfg["hp"])
        n = ActorCritic(obs_dim, action_dim, hidden=hpc["hidden"], critic_dim=critic_dim_for(hpc, obs_dim, n_agents))
        n.load_state_dict(torch.load(os.path.join(run_dir, f"agent_{i}.pt"), map_location="cpu"))
        n.eval()
        nets.append(n)
    return nets, cfg


# ------------------------------------------------------------------ final comparison
def final_evaluation(out, sets, episodes, env_kwargs=None):
    """IPPO (every trained seed) and the three rules on identical episodes of every experiment; seeds 20000+."""
    runs = sorted(glob.glob(os.path.join(out, "seed_*")))
    if env_kwargs is None and runs:                              # same environment settings as the training runs
        ek = json.load(open(os.path.join(runs[0], "train_log.json")))["config"]["env_kwargs"]
        env_kwargs = {k: v for k, v in ek.items() if k not in ("experiments", "n_agents", "random_rotation")}
    rows, pooled = [], {}
    for split, exps in sets.items():
        methods = {}
        for run in runs:
            nets, cfg = load_nets(run)
            label = resolve_hp(cfg["hp"])["algo"].upper()
            methods.setdefault(label, []).extend(run_eval(ippo_policy(nets), exps, episodes, 20_000, env_kwargs))
        for name, label in (("gradient", "Gradient only"), ("centring", "Gradient + wall avoidance"), ("random", "Random")):
            methods[label] = run_eval(rule_policy(name), exps, episodes, 20_000, env_kwargs)
        for label, rec in methods.items():
            pooled[(split, label)] = summarize(rec)
            for reg, k in exps:
                sub = [x for x in rec if x["model"] == reg.model and x["target"] == k + 1]
                rows.append(dict(split=split, model=reg.model, target=f"T{k + 1}", method=label, **summarize(sub)))
    if rows:
        with open(os.path.join(out, "results_by_experiment.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    srows = [dict(split=s, method=m, **q) for (s, m), q in pooled.items()]
    with open(os.path.join(out, "results_by_split.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0]))
        w.writeheader()
        w.writerows(srows)
    json.dump(srows, open(os.path.join(out, "results_by_split.json"), "w"), indent=2)
    print(f"\n{'split':11s} {'method':27s} {'success':>8s} {'agent':>7s} {'wall':>7s} {'branch':>7s} {'timeout':>8s} {'return':>8s}")
    for r in srows:
        print(f"{r['split']:11s} {r['method']:27s} {100 * r['success_rate']:7.1f}% {100 * r['agent_collision_rate']:6.1f}% "
              f"{100 * r['wall_collision_rate']:6.1f}% {100 * r['wrong_branch_rate']:6.1f}% {100 * r['timeout_rate']:7.1f}% "
              f"{r['mean_return']:8.1f}")
    print("saved", os.path.join(out, "results_by_split.csv"), "and results_by_experiment.csv")


def _train_job(j):
    """One seed, in its own process (single-threaded torch, so parallel seeds do not compete for cores)."""
    torch.set_num_threads(1)
    j = dict(j)
    sets = load_split(j.pop("regions"))
    train_ippo(j.pop("out_dir"), sets, **j)
    return True


def main(algo="ippo"):
    ap = argparse.ArgumentParser(description=f"{algo.upper()} on the 3D vessel task")
    ap.add_argument("--regions", default=r"D:\VMR\regions")
    ap.add_argument("--out", default=rf"D:\VMR\results\{algo}")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0, help="first seed (lets several seeds run in parallel)")
    ap.add_argument("--workers", type=int, default=1, help="seeds trained at the same time (one process per seed)")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--eval-every", type=int, default=15_000)
    ap.add_argument("--eval-episodes", type=int, default=10, help="validation episodes per experiment during training")
    ap.add_argument("--final-episodes", type=int, default=30, help="episodes per experiment in the final comparison")
    ap.add_argument("--config", default=None, help="JSON with hyperparameters; default = manual values")
    ap.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--no-rotation", action="store_true", help="train without the random rotation of the frame")
    ap.add_argument("--share", action="store_true", help="parameter sharing: one actor-critic for all robots")
    ap.add_argument("--no-share", action="store_true", help="MAPPO only: one actor-critic per robot instead of sharing")
    ap.add_argument("--env", action="append", default=[], help="environment setting NAME=VALUE (e.g. particle_radius_nm=200)")
    ap.add_argument("--hp", action="append", default=[], help="hyperparameter NAME=VALUE (e.g. log_std_init=-1.5)")
    a = ap.parse_args()
    sets = load_split(a.regions)
    for k, v in sets.items():
        print(f"{k:11s} {sorted({r.model for r, _ in v})}  ({len(v)} experiments)")
    hp = {}
    if a.config:
        d = json.load(open(a.config))
        hp = d.get("hp", d)
    hp.update({k: float(v) for k, v in (x.split("=", 1) for x in a.hp)})
    if a.share:
        hp["share"] = True
    if algo == "mappo" and not a.no_share:
        hp.setdefault("share", True)                             # MAPPO: parameter sharing by default
    tuned_for = str(hp.get("algo", "ippo" if a.config else algo)).lower()   # configs made before MAPPO existed are IPPO
    if tuned_for != algo:
        raise SystemExit(f"--config was tuned for {tuned_for.upper()}, but this script trains {algo.upper()}")
    hp["algo"] = algo
    env_kwargs = {k: (v.lower() == "true") if v.lower() in ("true", "false") else float(v)
                  for k, v in (x.split("=", 1) for x in a.env)}
    if not a.evaluate_only:
        print("hyperparameters:", resolve_hp(hp), "\nenvironment overrides:", env_kwargs, flush=True)
        seeds = list(range(a.seed_start, a.seed_start + a.seeds))
        jobs = [dict(regions=a.regions, out_dir=os.path.join(a.out, f"seed_{s}"), seed=s, total_steps=a.steps,
                     eval_every=a.eval_every, eval_episodes=a.eval_episodes, hp=hp, env_kwargs=env_kwargs,
                     random_rotation=not a.no_rotation) for s in seeds]
        if a.workers <= 1:
            for j in jobs:
                print(f"=== training seed {j['seed']} ===", flush=True)
                _train_job(j)
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            print(f"=== training seeds {seeds} with {a.workers} workers ===", flush=True)
            with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
                for j, _ in zip(jobs, ex.map(_train_job, jobs)):
                    print(f"=== seed {j['seed']} finished ===", flush=True)
    final_evaluation(a.out, sets, a.final_episodes, None if a.evaluate_only else (env_kwargs or None))


if __name__ == "__main__":
    main("ippo")
