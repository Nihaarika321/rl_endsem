r"""
qmix3d.py  --  QMIX for the nanorobot swarm in the real 3D vessel regions (env3d.py).

QMIX (Rashid et al. 2018): every robot has a utility Q_i(o_i, a_i) computed from its OWN observation; during training a
mixing network combines them into a team value Q_tot = f(Q_1, Q_2, Q_3; s), monotonic in every Q_i (the mixing weights
are made non-negative by hypernetworks that read the global state s).  Monotonicity means that each robot greedily
maximising its own Q_i also maximises Q_tot, so execution stays decentralised: at test time each robot only uses its
own observation, exactly like IPPO and MAPPO.  The mixer is used ONLY during training.

Same task, same comparison protocol as ippo3d.py / mappo3d.py:
    observation   the same 17 numbers per robot
    network       one Q-network shared by all robots (parameter sharing, like the PPO methods), MLP, no RNN
    actions       QMIX needs a discrete action set: 26 preferred directions (the 3x3x3 grid of {-1,0,1}^3 minus the
                  centre, normalised).  The environment, physics, rewards and penalties are unchanged; the
                  discretisation was checked with the rule policies in calibrate_env3d.py.
    state s       the 3 observations (zeros for robots that have finished) + the 3 still-active flags = 54 numbers
    team reward   sum of the rewards of the robots active at that step (x reward_scale); a finished robot's Q is
                  masked to 0 in the mixer
    data split, random rotation during training, validation checks, checkpoint = best mean validation return,
    final evaluation on seeds 20000+ with the same rule baselines: all identical to the PPO methods.
Nothing is hand-coded to avoid walls or other robots: avoidance must be learned from the rewards.

Training details: transition replay buffer, epsilon-greedy exploration (per robot, linear decay), double-Q targets,
hard target-network updates, Adam, gradient-norm clipping.  The 400-step time limit is treated as an episode end.
Multi-step (n-step) returns, default n = 5: with ordinary 1-step targets the team value diverged (it grew without bound
even with a gentler loss, slower target updates, a lower learning rate or a lower discount).  This is the known
overestimation problem of value decomposition (e.g. Pan et al. 2021, RES): the 26 directions have almost equal values
at any single step, so the max in the target mostly picks noise, and summing three robots triples that bias.  An
n-step target uses n real rewards before the max, which removed the divergence.  n-step returns are a standard part
of value-based RL (Sutton & Barto; Hessel et al. 2018, Rainbow; TD(lambda) in PyMARL2, Hu et al. 2021).

Stopping and resuming: progress (networks, optimiser, replay buffer, log) is saved to <out>/seed_<k>/resume.pt at
every validation check.  Run the SAME command again to continue; finished seeds are skipped.

Outputs in <out>/seed_<k>/
    agent_0.pt / mixer.pt              best checkpoint (highest mean validation return)
    final_agent_0.pt / final_mixer.pt  last checkpoint
    train_log.json                     episodes, updates, validation evaluations, timing, settings
and, after training, in <out>/  results_by_experiment.csv, results_by_split.csv / .json  (same format as ippo3d.py)

Run:  python qmix3d.py --regions D:\VMR\regions --out D:\VMR\results\qmix --config D:\VMR\results\tuning_qmix\best_config.json
          --seeds 5 --workers 4 --steps 1000000 --eval-every 50000 --env particle_radius_nm=300 --env target_scale=1.5
      python qmix3d.py --regions D:\VMR\regions --out D:\VMR\results\qmix_test --seeds 1 --steps 60000    (quick test)
      python qmix3d.py --regions D:\VMR\regions --out D:\VMR\results\qmix --evaluate-only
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
import torch.nn.functional as F

from env3d import VesselSwarmEnv3D
from ippo3d import load_split, rule_policy, run_eval, summarize

DEFAULT_HP = dict(hidden=64, mixing_embed=32, hypernet_hidden=64, lr=5e-4, gamma=0.99, batch_size=256,
                  buffer_size=100_000, target_update=200, eps_start=1.0, eps_end=0.05, eps_anneal_steps=100_000,
                  train_every=2, learn_start=5_000, max_grad_norm=10.0, reward_scale=0.1, double_q=True, huber=False, n_step=5,
                  share=True, algo="qmix")
INT_KEYS = ("n_step", "hidden", "mixing_embed", "hypernet_hidden", "batch_size", "buffer_size", "target_update",
            "eps_anneal_steps", "train_every", "learn_start")


def make_dirs():
    """26 unit vectors: the 3x3x3 grid {-1,0,1}^3 without the centre (6 faces, 12 edges, 8 corners)."""
    g = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)],
                 dtype=np.float64)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


DIRS = make_dirs()
N_ACTIONS = len(DIRS)


def resolve_hp(hp=None):
    P = dict(DEFAULT_HP)
    P.update({k: v for k, v in (hp or {}).items() if k in DEFAULT_HP})
    for k in INT_KEYS:
        P[k] = int(P[k])
    P["double_q"] = bool(P["double_q"])
    P["huber"] = bool(P["huber"])
    P["share"] = True                                   # QMIX here always shares the agent network
    P["algo"] = str(P["algo"]).lower()
    if P["algo"] != "qmix":
        raise ValueError(f"qmix3d.py cannot train algo={P['algo']}")
    return P


# ------------------------------------------------------------------ networks
class AgentQ(nn.Module):
    """Per-robot utility Q_i(o_i, .) for the 26 directions.  One network, shared by all robots."""
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, obs):
        return self.net(obs)


class QMixer(nn.Module):
    """Monotonic mixing network (Rashid et al. 2018): weights from hypernetworks of the state, made non-negative."""
    def __init__(self, n_agents, state_dim, embed=32, hyper_hidden=64):
        super().__init__()
        self.n, self.embed = n_agents, embed
        self.hyper_w1 = nn.Sequential(nn.Linear(state_dim, hyper_hidden), nn.ReLU(), nn.Linear(hyper_hidden, n_agents * embed))
        self.hyper_b1 = nn.Linear(state_dim, embed)
        self.hyper_w2 = nn.Sequential(nn.Linear(state_dim, hyper_hidden), nn.ReLU(), nn.Linear(hyper_hidden, embed))
        self.hyper_v = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, q, s):                            # q: (B, n), s: (B, state_dim) -> (B,)
        w1 = torch.abs(self.hyper_w1(s)).view(-1, self.n, self.embed)
        h = F.elu(torch.bmm(q.unsqueeze(1), w1).squeeze(1) + self.hyper_b1(s))
        w2 = torch.abs(self.hyper_w2(s))
        return (h * w2).sum(1) + self.hyper_v(s).squeeze(1)


def global_state(obs, active):
    return np.concatenate([np.asarray(o, np.float32) for o in obs] + [np.asarray(active, np.float32)])


def qmix_policy(qnet):
    @torch.no_grad()
    def act(i, obs):
        return DIRS[int(qnet(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax(1).item())]
    return act


# ------------------------------------------------------------------ replay buffer
class Replay:
    def __init__(self, size, n_agents, obs_dim):
        self.size, self.ptr, self.full = size, 0, False
        self.obs = np.zeros((size, n_agents, obs_dim), np.float32)
        self.next_obs = np.zeros((size, n_agents, obs_dim), np.float32)
        self.act = np.zeros((size, n_agents), np.int64)
        self.mask = np.zeros((size, n_agents), np.float32)        # robot active when acting
        self.next_mask = np.zeros((size, n_agents), np.float32)   # robot still active afterwards
        self.rew = np.zeros(size, np.float32)
        self.disc = np.zeros(size, np.float32)          # discount for the bootstrap (0 = episode ended)

    def __len__(self):
        return self.size if self.full else self.ptr

    def add(self, obs, act, mask, rew, next_obs, next_mask, disc):
        k = self.ptr
        self.obs[k], self.act[k], self.mask[k], self.rew[k] = obs, act, mask, rew
        self.next_obs[k], self.next_mask[k], self.disc[k] = next_obs, next_mask, disc
        self.ptr = (k + 1) % self.size
        self.full = self.full or self.ptr == 0

    def sample(self, rng, batch):
        idx = rng.integers(len(self), size=batch)
        return {k: torch.as_tensor(getattr(self, k)[idx]) for k in
                ("obs", "next_obs", "act", "mask", "next_mask", "rew", "disc")}

    def state_dict(self):
        n = len(self)
        return dict(size=self.size, ptr=self.ptr, full=self.full,
                    **{k: getattr(self, k)[:n].copy() for k in ("obs", "next_obs", "act", "mask", "next_mask", "rew", "disc")})

    def load_state_dict(self, d):
        n = len(d["rew"])
        for k in ("obs", "next_obs", "act", "mask", "next_mask", "rew", "disc"):
            getattr(self, k)[:n] = d[k]
        self.ptr, self.full = d["ptr"], d["full"]


class NStep:
    """Turns single team transitions into n-step ones: reward = sum_{j<m} gamma^j r_{t+j}, bootstrap from the state
    m steps later with discount gamma^m (0 if the swarm episode ended).  n = 1 is ordinary one-step QMIX."""
    def __init__(self, n, gamma):
        self.n, self.gamma, self.q = n, gamma, []

    def push(self, buf, obs, act, mask, rew, next_obs, next_mask, done):
        self.q.append((obs, act, mask, rew))
        if done:
            while self.q:
                self._emit(buf, next_obs, next_mask, 0.0)
        elif len(self.q) >= self.n:
            self._emit(buf, next_obs, next_mask, self.gamma ** len(self.q))

    def _emit(self, buf, next_obs, next_mask, disc):
        obs, act, mask, _ = self.q[0]
        R = sum(self.gamma ** j * r for j, (_, _, _, r) in enumerate(self.q))
        buf.add(obs, act, mask, R, next_obs, next_mask, disc)
        self.q.pop(0)


def to_state(obs, mask):                                  # batched global state: (B, n*obs_dim + n)
    return torch.cat([obs.reshape(obs.shape[0], -1), mask], 1)


def qmix_update(qnet, tnet, mixer, tmixer, opt, b, P):
    B, n = b["act"].shape
    od = b["obs"].shape[-1]
    q_all = qnet(b["obs"].reshape(B * n, od)).view(B, n, -1)
    q = q_all.gather(2, b["act"].unsqueeze(2)).squeeze(2) * b["mask"]
    q_tot = mixer(q, to_state(b["obs"], b["mask"]))
    with torch.no_grad():
        nxt = b["next_obs"].reshape(B * n, od)
        tq = tnet(nxt).view(B, n, -1)
        a_star = qnet(nxt).view(B, n, -1).argmax(2, keepdim=True) if P["double_q"] else tq.argmax(2, keepdim=True)
        tq = tq.gather(2, a_star).squeeze(2) * b["next_mask"]
        target = b["rew"] + b["disc"] * tmixer(tq, to_state(b["next_obs"], b["next_mask"]))
    td = q_tot - target
    loss = F.smooth_l1_loss(q_tot, target) if P["huber"] else (td ** 2).mean()
    opt.zero_grad()
    loss.backward()
    gn = nn.utils.clip_grad_norm_(list(qnet.parameters()) + list(mixer.parameters()), P["max_grad_norm"])
    opt.step()
    return dict(loss=float(loss.item()), q_tot=float(q_tot.mean().item()), td_abs=float(td.abs().mean().item()),
                grad_norm=float(gn))


# ------------------------------------------------------------------ training
def train_qmix(out_dir, sets, seed=0, total_steps=300_000, n_agents=3, eval_every=15_000, eval_episodes=10,
               env_kwargs=None, hp=None, log_every=10_000, quiet=False, random_rotation=True):
    P = resolve_hp(hp)
    env_kwargs = dict(env_kwargs or {})
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "resume.pt")
    if os.path.exists(os.path.join(out_dir, "train_log.json")) and os.path.exists(os.path.join(out_dir, "agent_0.pt")) \
            and not os.path.exists(ckpt_path):
        if not quiet:
            print(f"  [seed {seed}] already finished, skipped", flush=True)
        return None, json.load(open(os.path.join(out_dir, "train_log.json")))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 999)
    env = VesselSwarmEnv3D(sets["train"], n_agents=n_agents, seed=seed, **dict(env_kwargs, random_rotation=random_rotation))
    od = env.obs_dim
    sdim = n_agents * od + n_agents
    qnet, mixer = AgentQ(od, N_ACTIONS, P["hidden"]), QMixer(n_agents, sdim, P["mixing_embed"], P["hypernet_hidden"])
    tnet, tmixer = copy.deepcopy(qnet), copy.deepcopy(mixer)
    opt = torch.optim.Adam(list(qnet.parameters()) + list(mixer.parameters()), lr=P["lr"])
    buf = Replay(P["buffer_size"], n_agents, od)
    nstep = NStep(P["n_step"], P["gamma"])
    log = dict(config=dict(seed=seed, total_steps=total_steps, n_agents=n_agents, hp=P, env_kwargs=env.config(),
                           split={k: sorted({r.model for r, _ in v}) for k, v in sets.items()},
                           train_random_rotation=random_rotation, n_actions=N_ACTIONS),
               episodes=[], updates=[], evals=[], timing={})
    steps, grad_steps, next_eval, next_log, elapsed_before = 0, 0, eval_every, log_every, 0.0
    best = dict(score=-1e18, step=0, states=None)
    obs = env.reset(seed=seed)
    if os.path.exists(ckpt_path):                                 # resume an interrupted run
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for m, k in ((qnet, "qnet"), (mixer, "mixer"), (tnet, "tnet"), (tmixer, "tmixer"), (opt, "opt")):
            m.load_state_dict(ck[k])
        buf.load_state_dict(ck["buffer"])
        log, best = ck["log"], ck["best"]
        steps, grad_steps, next_eval, next_log, elapsed_before = (ck["steps"], ck["grad_steps"], ck["next_eval"],
                                                                  ck["next_log"], ck["elapsed"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["np_rng"])
        rng.bit_generator.state = ck["rng"]
        env._rng.bit_generator.state = ck["env_rng"]
        obs = env.reset()                                         # the interrupted swarm episode is started again
        if not quiet:
            print(f"  [seed {seed}] resumed from step {steps}", flush=True)
    t_start = time.time() - elapsed_before
    cur_ret, cur_dmin = [0.0] * n_agents, [[] for _ in range(n_agents)]
    recent_ups = []

    def save_checkpoint():
        torch.save(dict(qnet=qnet.state_dict(), mixer=mixer.state_dict(), tnet=tnet.state_dict(),
                        tmixer=tmixer.state_dict(), opt=opt.state_dict(), buffer=buf.state_dict(), log=log, best=best,
                        steps=steps, grad_steps=grad_steps, next_eval=next_eval, next_log=next_log,
                        elapsed=time.time() - t_start, torch_rng=torch.get_rng_state(), np_rng=np.random.get_state(),
                        rng=rng.bit_generator.state, env_rng=env._rng.bit_generator.state), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)                 # never leaves a half-written file

    def do_eval():
        qnet.eval()
        q = summarize(run_eval(qmix_policy(qnet), sets["validation"], eval_episodes, 10_000 + seed, env_kwargs, n_agents))
        qnet.train()
        q["timestep"] = steps
        log["evals"].append(q)
        if q["mean_return"] > best["score"]:
            best.update(score=q["mean_return"], step=steps,
                        states=dict(qnet=copy.deepcopy(qnet.state_dict()), mixer=copy.deepcopy(mixer.state_dict())))
        return q

    while steps < total_steps:
        eps = max(P["eps_end"], P["eps_start"] - (P["eps_start"] - P["eps_end"]) * steps / P["eps_anneal_steps"])
        was = list(env.active)
        with torch.no_grad():
            greedy = qnet(torch.as_tensor(np.stack(obs), dtype=torch.float32)).argmax(1).numpy()
        a_idx = np.where(rng.random(n_agents) < eps, rng.integers(N_ACTIONS, size=n_agents), greedy)
        a_idx = np.where(was, a_idx, 0)
        nxt, rew, term, trunc, info = env.step([DIRS[a_idx[i]] if was[i] else np.zeros(3) for i in range(n_agents)])
        steps += 1
        done = env.all_done()
        team_r = P["reward_scale"] * sum(rew[i] for i in range(n_agents) if was[i])
        nstep.push(buf, np.stack(obs), a_idx, np.array(was, np.float32), team_r, np.stack(nxt),
                   np.array(env.active, np.float32), done)
        for i in range(n_agents):
            if not was[i]:
                continue
            cur_ret[i] += rew[i]
            if info[i].get("min_agent_distance") is not None:
                cur_dmin[i].append(info[i]["min_agent_distance"])
            if term[i] or trunc[i]:
                log["episodes"].append(dict(agent=i, timestep=steps, ret=cur_ret[i], length=info[i]["episode_len"],
                                            reason=info[i]["reason"], model=env.region.model, target=env.k + 1,
                                            min_agent_distance=float(min(cur_dmin[i])) if cur_dmin[i] else None))
                cur_ret[i], cur_dmin[i] = 0.0, []
        obs = env.reset() if done else nxt

        if steps >= P["learn_start"] and steps % P["train_every"] == 0 and len(buf) >= P["batch_size"]:
            d = qmix_update(qnet, tnet, mixer, tmixer, opt, buf.sample(rng, P["batch_size"]), P)
            grad_steps += 1
            recent_ups.append(d)
            if grad_steps % P["target_update"] == 0:
                tnet.load_state_dict(qnet.state_dict())
                tmixer.load_state_dict(mixer.state_dict())

        if steps >= next_log:                                     # compact training log every log_every steps
            if recent_ups:
                log["updates"].append(dict(timestep=steps, grad_steps=grad_steps, epsilon=eps,
                                           **{k: float(np.mean([u[k] for u in recent_ups])) for k in recent_ups[0]}))
            if not quiet:
                recent = log["episodes"][-90:]
                fr = lambda r: np.mean([e["reason"] == r for e in recent]) if recent else float("nan")
                print(f"  [seed {seed}] step {steps:>7}  train(last 90): success={fr('success'):.2f} "
                      f"agent_coll={fr('agent_collision'):.2f} wall={fr('wall_collision'):.2f}  eps={eps:.2f}  "
                      f"loss={np.mean([u['loss'] for u in recent_ups]) if recent_ups else float('nan'):.3f}  "
                      f"{steps / (time.time() - t_start):.0f} steps/s", flush=True)
            recent_ups = []
            next_log += log_every

        if steps >= next_eval:
            q = do_eval()
            next_eval += eval_every
            save_checkpoint()
            if not quiet:
                print(f"  [seed {seed}] step {steps:>7}  VALIDATION success={q['success_rate']:.2f} "
                      f"agent_coll={q['agent_collision_rate']:.2f} wall={q['wall_collision_rate']:.2f} "
                      f"wrong_branch={q['wrong_branch_rate']:.2f} return={q['mean_return']:.1f}", flush=True)

    if not log["evals"] or log["evals"][-1]["timestep"] != steps:
        do_eval()
    wall = time.time() - t_start
    log["timing"] = dict(train_seconds=wall, steps_per_second=steps / wall, total_env_steps=steps, grad_steps=grad_steps)
    torch.save(qnet.state_dict(), os.path.join(out_dir, "final_agent_0.pt"))
    torch.save(mixer.state_dict(), os.path.join(out_dir, "final_mixer.pt"))
    qnet.load_state_dict(best["states"]["qnet"])
    mixer.load_state_dict(best["states"]["mixer"])
    torch.save(qnet.state_dict(), os.path.join(out_dir, "agent_0.pt"))
    torch.save(mixer.state_dict(), os.path.join(out_dir, "mixer.pt"))
    log["config"]["selected_checkpoint_step"] = best["step"]
    log["config"]["checkpoint_rule"] = "best mean return on the validation vessel (seeds 10000+), never the test vessel"
    with open(os.path.join(out_dir, "train_log.json"), "w") as f:
        json.dump(log, f)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)                                      # finished: the resume file is no longer needed
    return qnet, log


def load_qnet(run_dir, obs_dim=17):
    cfg = json.load(open(os.path.join(run_dir, "train_log.json")))["config"]
    q = AgentQ(obs_dim, N_ACTIONS, resolve_hp(cfg["hp"])["hidden"])
    q.load_state_dict(torch.load(os.path.join(run_dir, "agent_0.pt"), map_location="cpu"))
    q.eval()
    return q, cfg


# ------------------------------------------------------------------ final comparison
def final_evaluation(out, sets, episodes, env_kwargs=None):
    """QMIX (every trained seed) and the three rules on identical episodes of every experiment; seeds 20000+.
    Same episodes, same seeds and same output files as ippo3d.py."""
    runs = sorted(glob.glob(os.path.join(out, "seed_*")))
    runs = [r for r in runs if os.path.exists(os.path.join(r, "agent_0.pt"))]
    if env_kwargs is None and runs:                              # same environment settings as the training runs
        ek = json.load(open(os.path.join(runs[0], "train_log.json")))["config"]["env_kwargs"]
        env_kwargs = {k: v for k, v in ek.items() if k not in ("experiments", "n_agents", "random_rotation")}
    rows, pooled = [], {}
    for split, exps in sets.items():
        methods = {}
        for run in runs:
            q, _ = load_qnet(run)
            methods.setdefault("QMIX", []).extend(run_eval(qmix_policy(q), exps, episodes, 20_000, env_kwargs))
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
    train_qmix(j.pop("out_dir"), sets, **j)
    return True


def main():
    ap = argparse.ArgumentParser(description="QMIX on the 3D vessel task")
    ap.add_argument("--regions", default=r"D:\VMR\regions")
    ap.add_argument("--out", default=r"D:\VMR\results\qmix")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0, help="first seed (lets several seeds run in parallel)")
    ap.add_argument("--workers", type=int, default=1, help="seeds trained at the same time (one process per seed)")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--eval-every", type=int, default=15_000)
    ap.add_argument("--eval-episodes", type=int, default=10, help="validation episodes per experiment during training")
    ap.add_argument("--final-episodes", type=int, default=30, help="episodes per experiment in the final comparison")
    ap.add_argument("--config", default=None, help="JSON with hyperparameters (tune3d.py --algo qmix best_config.json)")
    ap.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--no-rotation", action="store_true", help="train without the random rotation of the frame")
    ap.add_argument("--env", action="append", default=[], help="environment setting NAME=VALUE (e.g. target_scale=1.5)")
    ap.add_argument("--hp", action="append", default=[], help="hyperparameter NAME=VALUE (e.g. lr=3e-4)")
    a = ap.parse_args()
    sets = load_split(a.regions)
    for k, v in sets.items():
        print(f"{k:11s} {sorted({r.model for r, _ in v})}  ({len(v)} experiments)")
    hp = {}
    if a.config:
        d = json.load(open(a.config))
        hp = d.get("hp", d)
        tuned_for = str(hp.get("algo", "ippo")).lower()
        if tuned_for != "qmix":
            raise SystemExit(f"--config was tuned for {tuned_for.upper()}, but this script trains QMIX")
    hp.update({k: float(v) for k, v in (x.split("=", 1) for x in a.hp)})
    hp["algo"] = "qmix"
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
    main()
