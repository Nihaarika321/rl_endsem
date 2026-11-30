r"""
check_env3d.py  --  quick sanity check of the 3D environment on every region and target (no training).

Runs a baseline in all experiments (6 vessels x 3 targets) and prints how the robot episodes ended.
    gradient    steer along the sensed chemical gradient, no avoidance of walls or other robots
    centring    gradient, plus steering away from the wall when close to it; ignores the other robots
    random      random steering

Run:  python check_env3d.py --regions D:\VMR\regions
      python check_env3d.py --regions D:\VMR\regions --agents 1 --policy centring --episodes 10
"""
import argparse, glob, time, collections, os
import numpy as np
from env3d import VesselSwarmEnv3D, Region, gradient_heuristic, centring_heuristic

ap = argparse.ArgumentParser()
ap.add_argument("--regions", default=r"D:\VMR\regions")
ap.add_argument("--agents", type=int, default=3)
ap.add_argument("--policy", default="centring", choices=["gradient", "centring", "random"])
ap.add_argument("--episodes", type=int, default=8)
ap.add_argument("--rotate", action="store_true", help="random rotation of the frame every episode")
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.regions, "*", "region.npz")))
if not files:
    raise SystemExit(f"no region.npz found under {a.regions}")
n_agents, policy, eps, rot = a.agents, a.policy, a.episodes, a.rotate
regs = [Region(f) for f in files]
exps = [(r, k) for r in regs for k in range(3)]
env = VesselSwarmEnv3D(exps, n_agents=n_agents, random_rotation=rot, seed=0)
rng = np.random.default_rng(1); t0 = time.time(); steps = 0
print(f'{policy}, {n_agents} robot(s), {eps} episodes per experiment, rotation={rot}')
tot = collections.Counter()
for e, (r, k) in enumerate(exps):
    cnt = collections.Counter(); lens = []
    for ep in range(eps):
        obs = env.reset(seed=1000 * e + ep, experiment=e)
        while not env.all_done():
            acts = [gradient_heuristic(o) if policy == 'gradient' else centring_heuristic(o) if policy == 'centring' else rng.uniform(-1, 1, 3) for o in obs]
            obs, rew, te, tr, info = env.step(acts); steps += n_agents
            for i in range(n_agents):
                if te[i] or tr[i]:
                    cnt[info[i]['reason']] += 1; lens.append(info[i]['episode_len'])
    tot.update(cnt); n = sum(cnt.values())
    print(f"  {r.model} T{k+1}: " + ", ".join(f"{a} {100*cnt[a]/n:.0f}%" for a in ['success','wall_collision','agent_collision','wrong_branch','timeout'] if cnt[a]) + f"   mean len {np.mean(lens):.0f}")
n = sum(tot.values())
print('ALL: ' + ", ".join(f"{a} {100*tot[a]/n:.1f}%" for a in tot) + f"   | {1e6*(time.time()-t0)/steps:.0f} us per robot step")
