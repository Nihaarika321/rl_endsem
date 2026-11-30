"""
env3d.py  --  Nanorobot swarm chemotaxis in real 3D vessel geometry (fork regions from build_regions.py).

The swarm starts in a parent vessel upstream of a fork.  The target is a diseased patch on the vessel WALL in one
of the branches.  Robots sense only local quantities; nothing in the physics keeps them off the walls, apart from
each other, or out of the wrong branch: that must be learned from the rewards.

Motion: an active Brownian particle in a flow, exactly Eqs. 1 and 2 of Colabrese et al. 2017 (PRL 118, 158004):
    position      dx/dt = u + v_s p + sqrt(2 D_0) eta
    orientation   dp/dt = (1 / 2B) [k_a - (k_a . p) p]  +  (1/2) omega x p  +  sqrt(2 D_R) xi
    p        unit heading of the robot; it thrusts only along p, at constant speed v_s (= max_step per step);
             with throttle=True the length of the action (0..1) scales v_s, so a robot can slow down
    k_a      preferred direction = the ACTION chosen by the policy (3 numbers, only the direction matters);
             the robot turns towards it over about B steps, it cannot change direction instantly
    u        blood flow: parabolic (Poiseuille) profile along the local vessel direction,
             u = 2 * flow_speed * (1 - (rho / R)^2), zero at the wall, fastest on the centre line
    omega    vorticity of that flow, |omega| = 4 * flow_speed * rho / R^2: zero on the centre line, largest at the
             wall, so the flow turns robots that swim near a wall (same term as Zottl & Stark 2012)
    D_R      rotational Brownian diffusion, Stokes-Einstein-Debye     D_R = kB T / (8 pi eta r^3)
    D_0      translational Brownian diffusion of the SAME sphere, D_0 = (4/3) a^2 D_R (Stokes-Einstein / -Debye
             ratio), with a = robot_radius_units, so it is expressed in simulation units
    eta      blood plasma viscosity, 1.2 mPa s;  T = 310.15 K
    One step is 1 ms; the orientation equation is integrated in rot_substeps sub-steps.

Signal (static field; steady diffusion from a source with first-order breakdown, cf. Heinrich et al. 2017):
    C(d) = d0 / (d + d0) * exp(-d / decay_length),      C = 1 at the target
    d = distance to the target measured ALONG THE VESSEL (so it cannot leak through a wall into the next branch),
        blending into the straight-line distance to the wall patch once the robot is in the target's segment.

Observation, 17 numbers per robot, all local (no absolute position):
    1      concentration, on a log scale
    2-4    direction of the concentration gradient (unit vector)
    5      distance to the nearest wall / sim_radius
    6-8    direction away from the nearest wall (unit vector)
    9-14   vectors to the two nearest other robots (2 x 3) / 30, clipped
    15-17  the robot's own heading p (unit vector)
With random_rotation=True every episode is seen in a randomly rotated frame, so the policy cannot memorise the
orientation of a particular vessel.

Reward per step
    + progress_scale * (log C_t - log C_{t-1})     chemotaxis progress (relative change, i.e. logarithmic sensing)
    - control_cost * (1 - k_a . p)   steering effort (0 when already pointing along the command),  - time_penalty
    - wall_proximity_penalty * (1 - d_wall / wall_margin)      inside the wall margin
    - proximity_penalty * (1 - d / proximity_radius)           another robot closer than proximity_radius
Terminal
    + success_bonus       docking: within target_radius * target_scale of the diseased wall patch
                          (target_radius = 0.8 x local vessel radius, from build_regions.py)
    - wall_penalty        touching the wall anywhere else
    - collision_penalty   robot-robot collision (swept distance < collision_distance)
    - lost_penalty        wrong branch (distance to the target grew by wrong_branch_margin) or left the region
    timeout               after max_steps

Start: start_mode="file" (default) releases the robots in single file along the parent vessel, start_gap apart,
in random order (like a short bolus injection); "abreast" places them side by side around the vessel axis.
Episodes are synchronous swarm episodes as in env.py: all robots launch together, each ends on its own outcome.
"""

import numpy as np
from scipy.spatial import cKDTree

K_B, T_BODY, WATER_VISCOSITY, PLASMA_VISCOSITY = 1.380649e-23, 310.15, 6.9e-4, 1.2e-3


def stokes_einstein_D(radius_m, viscosity=WATER_VISCOSITY):
    return K_B * T_BODY / (6 * np.pi * viscosity * radius_m)


def rotational_D(radius_m, viscosity=WATER_VISCOSITY):
    """Stokes-Einstein-Debye rotational diffusion of a sphere, rad^2 / s."""
    return K_B * T_BODY / (8 * np.pi * viscosity * radius_m ** 3)


def min_swept_distance(p0, p1, q0, q1):
    """Smallest distance between two points that each move linearly during the step (no tunnelling)."""
    d0 = p0 - q0
    dv = (p1 - p0) - (q1 - q0)
    vv = float(dv @ dv)
    t = 0.0 if vv < 1e-12 else min(max(-float(d0 @ dv) / vv, 0.0), 1.0)
    return float(np.linalg.norm(d0 + t * dv))


class Region:
    """Geometry of one fork region (region.npz from build_regions.py), in simulation units."""

    def __init__(self, path):
        z = np.load(path)
        self.path = str(path)
        self.model = str(z["model"])
        self.nodes = z["nodes"].astype(float)
        self.node_radius = z["node_radius"].astype(float)
        self.node_flow = z["node_flow"].astype(float)
        self.dT = z["node_dist_to_target"].astype(float)            # (targets, nodes)
        self.dfork = z["node_dist_from_fork"].astype(float)
        self.limit = float(z["region_limit"])
        self.wall = z["wall_points"].astype(float)
        self.wall_n = z["wall_normals"].astype(float)               # pointing out of the lumen
        self.wall_faces = z["wall_faces"]
        self.start_point = z["start_point"].astype(float)
        self.start_dir = z["start_dir"].astype(float)
        self.start_node = int(z["start_node"])
        self.dstart = z["node_dist_from_start"].astype(float)
        self.fork_point = z["fork_point"].astype(float)
        self.target_points = z["target_points"].astype(float)
        self.target_centres = z["target_centre_points"].astype(float)
        self.target_radius = z["target_radius"].astype(float)
        self.target_path = z["target_path_length"].astype(float)
        self.n_targets = len(self.target_points)
        self.ntree = cKDTree(self.nodes)
        self.wtree = cKDTree(self.wall)
        ahead = self.ntree.query(self.nodes + 4.0 * self.node_flow)[1]
        self.dsign = np.where(self.dT[:, ahead] - self.dT >= 0, 1.0, -1.0)   # +1: distance grows along the flow

    def wall_info(self, p):
        """(signed distance to the wall, >0 inside the lumen;  unit vector pointing away from the wall)."""
        j = self.wtree.query(p)[1]
        n = self.wall_n[j]
        return float(-(p - self.wall[j]) @ n), -n

    def node(self, p):
        return int(self.ntree.query(p)[1])

    def flow(self, p, wall_dist, mean_speed):
        """Poiseuille flow velocity u and its vorticity omega at p."""
        j = self.node(p)
        f = self.node_flow[j]
        rel = p - self.nodes[j]
        radial = rel - (rel @ f) * f
        rho = float(np.linalg.norm(radial))
        R = max(rho + max(wall_dist, 0.0), 1e-6)
        u = f * (2.0 * mean_speed * max(0.0, 1.0 - (rho / R) ** 2))
        if rho < 1e-9 or rho >= R:
            return u, np.zeros(3)
        return u, (4.0 * mean_speed * rho / R ** 2) * np.cross(f, radial / rho)

    def distance(self, P, k):
        """Distance to target k for an array of points P (m,3): along the vessel far away, straight line nearby."""
        j = self.ntree.query(P)[1]
        f = self.node_flow[j]
        ax = self.dT[k, j] + self.dsign[k, j] * np.einsum("ij,ij->i", P - self.nodes[j], f)
        ax = np.maximum(ax, 0.0)
        eu = np.linalg.norm(P - self.target_points[k], axis=1)
        Rt = float(np.linalg.norm(self.target_points[k] - self.target_centres[k]))
        w = np.clip(ax / (3.0 * Rt), 0.0, 1.0)
        return (1 - w) * eu + w * np.sqrt(ax ** 2 + Rt ** 2)


class VesselSwarmEnv3D:
    NEIGHBOUR_SCALE = 30.0
    SIM_RADIUS = 15.0

    def __init__(self, experiments, n_agents=3, max_steps=400, max_step=3.0, particle_radius_nm=100.0,
                 control_cost=0.01, time_penalty=0.01, progress_scale=6.0, success_bonus=20.0,
                 wall_penalty=10.0, wall_margin=3.0, wall_proximity_penalty=0.5,
                 collision_penalty=15.0, collision_distance=3.0, proximity_radius=8.0, proximity_penalty=1.0,
                 lost_penalty=10.0, wrong_branch_margin=120.0,
                 flow_speed=1.0, decay_length=250.0, source_size=10.0,
                 align_time=0.5, rot_noise_scale=1.0, rot_substeps=4, throttle=False,
                 viscosity=PLASMA_VISCOSITY, robot_radius_units=1.5,
                 target_scale=1.0, start_mode="file", start_gap=15.0, start_spread=0.45, start_jitter=1.0, obs_noise_std=0.0,
                 random_rotation=False, seed=None):
        """experiments: list of (region.npz path or Region, target index 0..2)."""
        self._regions = {}
        self.experiments = []
        for reg, k in experiments:
            if not isinstance(reg, Region):
                reg = self._regions.setdefault(str(reg), Region(reg))
            self.experiments.append((reg, int(k)))
        self._config = dict(
            n_agents=n_agents, max_steps=max_steps, max_step=max_step, particle_radius_nm=particle_radius_nm,
            control_cost=control_cost, time_penalty=time_penalty, progress_scale=progress_scale,
            success_bonus=success_bonus, wall_penalty=wall_penalty, wall_margin=wall_margin,
            wall_proximity_penalty=wall_proximity_penalty, collision_penalty=collision_penalty,
            collision_distance=collision_distance, proximity_radius=proximity_radius,
            proximity_penalty=proximity_penalty, lost_penalty=lost_penalty, wrong_branch_margin=wrong_branch_margin,
            flow_speed=flow_speed, decay_length=decay_length, source_size=source_size, align_time=align_time,
            rot_noise_scale=rot_noise_scale, rot_substeps=rot_substeps, throttle=throttle, start_mode=start_mode,
            start_gap=start_gap, start_spread=start_spread, target_scale=target_scale, viscosity=viscosity,
            robot_radius_units=robot_radius_units,
            start_jitter=start_jitter, obs_noise_std=obs_noise_std, random_rotation=random_rotation)
        for k_, v_ in self._config.items():
            setattr(self, k_, v_)
        # Both Brownian noises come from ONE sphere of physical radius particle_radius_nm in blood plasma:
        #   rotational   D_R = kB T / (8 pi eta r^3)        (Stokes-Einstein-Debye), time step 1 ms
        #   translational from the same sphere via D_T / D_R = (4/3) a^2, with a = the robot's radius in
        #   simulation units (robot_radius_units, half the collision distance), so both noises are in the
        #   simulation's own units and consistent with each other.
        self.D_R = rotational_D(particle_radius_nm * 1e-9, viscosity) * rot_noise_scale ** 2   # rad^2 / s
        dt = 1e-3
        self.rot_std = float(np.sqrt(2 * self.D_R * dt))            # rad per step
        self.brownian_std = float(robot_radius_units * np.sqrt(2 * (4.0 / 3.0) * self.D_R * dt))   # units per step
        self.D_T_physical = stokes_einstein_D(particle_radius_nm * 1e-9, viscosity)               # m^2/s, reported
        self._rng = np.random.default_rng(seed)
        self.obs_dim, self.action_dim = 17, 3
        self.region, self.k, self.Q = self.experiments[0][0], self.experiments[0][1], np.eye(3)

    def config(self):
        c = dict(self._config)
        c["experiments"] = [(r.path, k) for r, k in self.experiments]
        return c

    # ------------------------------------------------------------------ signal
    def conc_from_d(self, d):
        return self.source_size / (d + self.source_size) * np.exp(-d / self.decay_length)

    def sense(self, p, h=1.5):
        """(distance to target, concentration, unit gradient direction) at p, by central differences."""
        P = np.vstack([p, p + h * np.eye(3), p - h * np.eye(3)])
        d = self.region.distance(P, self.k)
        c = self.conc_from_d(d)
        g = (np.log(c[1:4]) - np.log(c[4:7])) / (2 * h)
        n = np.linalg.norm(g)
        return float(d[0]), float(c[0]), (g / n if n > 1e-12 else np.zeros(3))

    # ------------------------------------------------------------ observations
    def _obs(self, i, exclude=()):
        if not self.active[i]:
            return np.zeros(self.obs_dim, dtype=np.float32)
        p = self.positions[i]
        _, c, g = self.sense(p)
        wd, away = self.region.wall_info(p)
        vecs = sorted(((np.linalg.norm(self.positions[j] - p), self.positions[j] - p) for j in range(self.n_agents)
                       if j != i and self.active[j] and j not in exclude), key=lambda t: t[0])
        nb = [v for _, v in vecs[:2]]
        while len(nb) < 2:
            nb.append(np.full(3, self.NEIGHBOUR_SCALE * 3))
        s, Q = self.NEIGHBOUR_SCALE, self.Q
        far = [bool(np.all(v == s * 3)) for v in nb]
        o = np.concatenate([[np.clip(1.0 + np.log10(max(c, 1e-12)) / 4.0, 0.0, 1.0)], Q @ g,
                            [np.clip(wd / self.SIM_RADIUS, 0.0, 2.0)], Q @ away,
                            np.clip((nb[0] if far[0] else Q @ nb[0]) / s, -3, 3),
                            np.clip((nb[1] if far[1] else Q @ nb[1]) / s, -3, 3), Q @ self.heading[i]]).astype(np.float32)
        if self.obs_noise_std > 0:
            o = o + self._rng.normal(0, self.obs_noise_std, o.shape).astype(np.float32)
        return o

    # ------------------------------------------------------------------- reset
    def reset(self, seed=None, experiment=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if experiment is None:
            experiment = int(self._rng.integers(len(self.experiments)))
        self.experiment = experiment
        self.region, self.k = self.experiments[experiment]
        if self.random_rotation:
            A = self._rng.normal(size=(3, 3))
            Q, Rm = np.linalg.qr(A)
            Q = Q * np.sign(np.diag(Rm))
            if np.linalg.det(Q) < 0:
                Q[:, 0] = -Q[:, 0]
            self.Q = Q
        else:
            self.Q = np.eye(3)
        reg, n = self.region, self.n_agents
        f = reg.start_dir
        u = np.cross(f, [0.0, 0.0, 1.0] if abs(f[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(f, u)
        R0 = reg.node_radius[reg.start_node]
        phase = self._rng.uniform(0, 2 * np.pi)
        self.positions, self.prev_logc, self.start_d, self.heading = [], [], [], []
        order = self._rng.permutation(n)                            # which robot leads is random
        for i in range(n):
            if self.start_mode == "file":                           # single file along the vessel, start_gap apart
                off = order[i] * self.start_gap
                down = reg.dfork < reg.dfork[reg.start_node] + 1e-6  # nodes between the start and the fork
                cand = np.nonzero(down)[0]
                j = cand[np.argmin(np.abs(reg.dstart[cand] - off))]
                p = reg.nodes[j] + self._rng.normal(0, self.start_jitter, 3)
            else:                                                   # "abreast": side by side around the vessel axis
                ang = phase + 2 * np.pi * i / max(n, 1)
                rad = self.start_spread * R0 if n > 1 else 0.0
                p = reg.start_point + rad * (np.cos(ang) * u + np.sin(ang) * v) + self._rng.normal(0, self.start_jitter, 3)
            for _ in range(20):                                    # pull back inside the wall margin if needed
                wd, away = reg.wall_info(p)
                if wd > self.wall_margin + 1.0:
                    break
                p = p + away * (self.wall_margin + 1.5 - wd)
            self.positions.append(p)
            h0 = reg.node_flow[reg.node(p)] + self._rng.normal(0, 0.2, 3)   # launched pointing roughly along the flow
            self.heading.append(h0 / np.linalg.norm(h0))
            d, c, _ = self.sense(p)
            self.prev_logc.append(np.log(c))
            self.start_d.append(d)
        self.step_counts = [0] * n
        self.episode_counts = [0] * n
        self.active = [True] * n
        return [self._obs(i) for i in range(n)]

    def all_done(self):
        return not any(self.active)

    # -------------------------------------------------------------------- step
    def step(self, actions):
        n, reg = self.n_agents, self.region
        rewards, terms, infos = [0.0] * n, [False] * n, [dict() for _ in range(n)]
        old = [p.copy() for p in self.positions]
        cand, acts = [], []
        for i in range(n):
            if not self.active[i]:
                cand.append(old[i])
                acts.append(np.zeros(3))
                continue
            ka = self.Q.T @ np.asarray(actions[i], float)           # preferred direction, policy -> world frame
            nrm = np.linalg.norm(ka)
            ka = ka / nrm if nrm > 1e-8 else self.heading[i].copy()
            speed = self.max_step * (min(nrm, 1.0) if self.throttle else 1.0)   # throttle: |action| sets the speed
            acts.append(ka)
            self.step_counts[i] += 1
            wd, _ = reg.wall_info(old[i])
            u, omega = reg.flow(old[i], wd, self.flow_speed)
            p, m, dt = self.heading[i], self.rot_substeps, 1.0 / self.rot_substeps
            mean_p = np.zeros(3)
            for _ in range(m):                                      # Colabrese Eq. 2, Euler-Maruyama on the sphere
                xi = self._rng.normal(0, self.rot_std * np.sqrt(dt), 3)
                dp = (ka - (ka @ p) * p) * (dt / (2.0 * self.align_time)) + 0.5 * np.cross(omega, p) * dt \
                    + (xi - (xi @ p) * p)
                p = p + dp
                p = p / np.linalg.norm(p)
                mean_p += p / m
            self.heading[i] = p
            cand.append(old[i] + speed * mean_p + u + self._rng.normal(0, self.brownian_std, 3))           # Eq. 1

        collided = set()
        for i in range(n):
            for j in range(i + 1, n):
                if self.active[i] and self.active[j] and \
                        min_swept_distance(old[i], cand[i], old[j], cand[j]) < self.collision_distance:
                    collided.update((i, j))

        tp, tr = reg.target_points[self.k], reg.target_radius[self.k] * self.target_scale
        for i in range(n):
            if not self.active[i]:
                continue
            a, pos = acts[i], cand[i]
            infos[i]["step_displacement"] = float(np.linalg.norm(pos - old[i]))
            self.positions[i] = pos
            if i in collided:
                rewards[i], terms[i] = -self.collision_penalty, True
                infos[i]["reason"] = "agent_collision"
                continue
            if np.linalg.norm(pos - tp) < tr:                       # docking on the diseased wall patch
                rewards[i], terms[i] = self.success_bonus, True
                infos[i]["reason"] = "success"
                continue
            wd, _ = reg.wall_info(pos)
            if wd < 0:
                rewards[i], terms[i] = -self.wall_penalty, True
                infos[i]["reason"] = "wall_collision"
                continue
            d, c, _ = self.sense(pos)
            infos[i]["dist_to_target"] = d
            j = reg.node(pos)
            if d > self.start_d[i] + self.wrong_branch_margin or reg.dfork[j] > reg.limit - 1.5 * self.SIM_RADIUS:
                rewards[i], terms[i] = -self.lost_penalty, True
                infos[i]["reason"] = "wrong_branch"
                continue
            logc = np.log(c)
            turn = 1.0 - float(a @ self.heading[i])                 # 0 when already pointing along the command
            r = self.progress_scale * (logc - self.prev_logc[i]) - self.control_cost * turn - self.time_penalty
            self.prev_logc[i] = logc
            infos[i]["wall_contact"] = bool(wd < self.wall_margin)
            if wd < self.wall_margin:
                r -= self.wall_proximity_penalty * (1 - wd / self.wall_margin)
            rewards[i] = r

        finished_now = {i for i in range(n) if terms[i]}
        for i in range(n):
            if not self.active[i] or i in finished_now:
                continue
            dmin = np.inf
            for j in range(n):
                if j == i or not self.active[j] or j in finished_now:
                    continue
                dmin = min(dmin, float(np.linalg.norm(self.positions[i] - self.positions[j])))
            if np.isfinite(dmin):
                infos[i]["min_agent_distance"] = dmin
                infos[i]["proximity_violation"] = bool(dmin < self.proximity_radius)
                if dmin < self.proximity_radius:
                    rewards[i] -= self.proximity_penalty * (1 - dmin / self.proximity_radius)

        truncs = [False] * n
        for i in range(n):
            if self.active[i] and not terms[i] and self.step_counts[i] >= self.max_steps:
                truncs[i] = True
                infos[i]["reason"] = "timeout"
        for i in range(n):
            if terms[i] or truncs[i]:
                infos[i]["final_position"] = self.positions[i].copy()
                infos[i]["episode_len"] = self.step_counts[i]
                infos[i]["experiment"] = self.experiment
                infos[i]["final_obs"] = self._obs(i, exclude=finished_now) if truncs[i] else None
        for i in range(n):
            if terms[i] or truncs[i]:
                self.episode_counts[i] += 1
                self.active[i] = False
        return [self._obs(i, exclude=finished_now) for i in range(n)], rewards, terms, truncs, infos


def gradient_heuristic(obs):
    """Baseline with no avoidance at all: steer along the sensed gradient direction."""
    return np.asarray(obs[1:4], float)


def centring_heuristic(obs, gain=2.0):
    """Hand-written baseline: steer along the gradient, plus away from the wall when closer than one sim radius.
    It ignores the other robots."""
    return np.asarray(obs[1:4], float) + gain * max(0.0, 1.0 - float(obs[4])) * np.asarray(obs[5:8], float)
