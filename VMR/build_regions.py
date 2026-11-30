"""
build_regions.py  --  Phase 1b (fork version): one navigation REGION per vessel, built around a real fork.

Why: on a single tube the swarm cannot take a wrong turn, the flow just carries it to the target.  Here the swarm
starts in a parent vessel upstream of a fork and the target sits down one of the branches, so the robots must read
the chemical signal and steer into the correct branch.

For every model in --geometry (output of extract_geometry.py) it
  1. cleans every branch centreline (drops the parts outside the vessel, re-centres it in the lumen, measures radius),
  2. joins the branches into one vessel graph (a branch is cut where it runs inside another one and linked there),
  3. orients the flow away from the inlet(s),
  4. picks the best fork: parent long enough upstream, both daughters long enough and not too thin,
  5. places the swarm start upstream of the fork and 3 targets:  T1 in daughter A,  T2 in daughter B,  T3 deeper in A;
     each target is a diseased patch ON THE VESSEL WALL of that cross-section, not a point floating in the lumen,
  6. computes, for every graph point, the distance ALONG THE VESSEL to each target (the chemical signal will use
     this, so it cannot leak through a wall into the neighbouring branch),
  7. rescales so the parent radius is --sim-radius simulation units.

Writes to <out>/<model>/   region.npz  (all the 3D environment needs)  and  region.png,   plus <out>/regions_summary.csv.

Run:  python build_regions.py --geometry D:\\VMR\\geometry --out D:\\VMR\\regions
"""

import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from build_routes import arclen, cube, net, recentre, resample, smooth, tangents, to_polydata, vertex_normals

H = 0.04                                                         # centreline spacing, cm


# ----------------------------------------------------------------------------- 1. clean one branch
def clean_branch(P, W, N, sgn, tree, loc):
    P = resample(P, max(8, int(arclen(P)[-1] / H)))
    d, j = tree.query(P)
    inside = sgn * np.einsum("ij,ij->i", P - W[j], N[j]) < 0
    runs, s0 = [], None
    for k, v in enumerate(np.append(inside, False)):
        if v and s0 is None:
            s0 = k
        if not v and s0 is not None:
            runs.append((s0, k))
            s0 = None
    if not runs:
        return None
    lo, hi = max(runs, key=lambda r: r[1] - r[0])
    if hi - lo < 8:
        return None
    P = P[lo:hi]
    r_med = float(np.median(d[lo:hi]))
    P, R, frac = recentre(P, loc, reach=8.0 * max(r_med, 0.03), n_rays=16, iters=3)
    good = (frac > 0.5) & (R > 0)
    if good.sum() < 5:
        return None
    R = np.interp(np.arange(len(P)), np.nonzero(good)[0], R[good])
    w = max(3, int(np.median(R) / H))
    P, R = smooth(P, w), smooth(R, 2 * w + 1)
    P = resample(P, max(8, int(arclen(P)[-1] / H)))
    R = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(R)), R)
    return P, R


# ----------------------------------------------------------------------------- 2. vessel graph
def build_graph(branches):
    """branches: list of (name, P, R).  Returns nodes, radius, branch id, sparse graph, branch slices, links."""
    order = sorted(range(len(branches)), key=lambda i: -arclen(branches[i][1])[-1] * np.median(branches[i][2]))
    acc_P, acc_R, acc_B, kept, links = [], [], [], {}, []
    for i in order:
        name, P, R = branches[i]
        if acc_P:
            AP, AR = np.concatenate(acc_P), np.concatenate(acc_R)
            dn, jn = cKDTree(AP).query(P)
            over = dn < 0.8 * AR[jn]
            ks = 0
            while ks < len(P) and over[ks]:
                ks += 1
            ke = 0
            while ke < len(P) - ks and over[len(P) - 1 - ke]:
                ke += 1
            if len(P) - ks - ke < 8:
                continue
            P, R = P[ks:len(P) - ke], R[ks:len(R) - ke]
        acc_P.append(P)
        acc_R.append(R)
        acc_B.append(np.full(len(P), i))
        kept[i] = len(acc_P) - 1
    X, R, B = np.concatenate(acc_P), np.concatenate(acc_R), np.concatenate(acc_B)
    offs = np.cumsum([0] + [len(p) for p in acc_P])
    slices = {i: (offs[k], offs[k + 1]) for i, k in kept.items()}
    rows, cols, wts = [], [], []
    for a, b in slices.values():
        idx = np.arange(a, b - 1)
        rows += list(idx)
        cols += list(idx + 1)
        wts += list(np.linalg.norm(X[idx + 1] - X[idx], axis=1))
    for i, (a, b) in slices.items():                              # link each branch end to another branch it touches
        other = B != i
        if not other.any():
            continue
        oi = np.nonzero(other)[0]
        t = cKDTree(X[oi])
        for end in (a, b - 1):
            dn, jn = t.query(X[end])
            if dn < 2.0 * max(R[oi[jn]], R[end]):
                rows.append(end)
                cols.append(oi[jn])
                wts.append(max(dn, 1e-6))
                links.append((int(end), int(oi[jn])))
    n = len(X)
    G = coo_matrix((wts + wts, (rows + cols, cols + rows)), shape=(n, n)).tocsr()
    return X, R, B, G, slices, links


# ----------------------------------------------------------------------------- 4. choose the fork
def choose_fork(X, R, B, G, slices, links, din, a):
    cands = []
    for end, j in links:
        bc, bp = B[end], B[j]                                     # child branch (its end touches), parent branch
        ca, cb = slices[bc]
        pa, pb = slices[bp]
        if not np.isfinite(din[j]) or din[end] < din[j]:           # the child must lie downstream of the parent point
            continue
        child = np.arange(end, cb) if end == ca else np.arange(end, ca - 1, -1)
        if din[child[-1]] < din[child[0]]:
            continue
        up = np.arange(j, pa - 1, -1) if din[pa] < din[min(pb - 1, j + 1)] or j == pb - 1 else np.arange(j, pb)
        down = np.arange(j, pb) if up[-1] <= j and len(up) and up[-1] < j or j == pa else np.arange(j, pa - 1, -1)
        if len(up) < 3 or len(down) < 3 or din[down[-1]] < din[j] or din[up[-1]] > din[j]:
            continue
        s_up, s_dn, s_ch = arclen(X[up]), arclen(X[down]), arclen(X[child])
        r_par = float(np.median(R[up][s_up < 12 * np.median(R[up][:10])]))
        rA = float(np.median(R[down][(s_dn > 3 * r_par) & (s_dn < 18 * r_par)])) if (s_dn > 3 * r_par).any() else 0
        rB = float(np.median(R[child][(s_ch > 3 * r_par) & (s_ch < 18 * r_par)])) if (s_ch > 3 * r_par).any() else 0
        if s_up[-1] < a.min_up * r_par or s_dn[-1] < a.min_a * r_par or s_ch[-1] < a.min_b * r_par:
            continue
        ratio = min(rA, rB) / r_par
        if ratio < a.min_ratio or max(rA, rB) / r_par > 1.6:
            continue
        cands.append(dict(score=ratio + 0.02 * min(s_ch[-1] / r_par, 30) / 30, j=int(j), end=int(end), up=up, down=down,
                          child=child, r_par=r_par, rA=rA, rB=rB, s_up=s_up, s_dn=s_dn, s_ch=s_ch))
    return max(cands, key=lambda c: c["score"]) if cands else None


# ----------------------------------------------------------------------------- one model
def build(gfile, out_root, a):
    g = np.load(gfile)
    model = str(g["model_name"]) if "model_name" in g else os.path.basename(os.path.dirname(gfile))
    W, F = g["wall_points"].astype(float), g["wall_faces"].astype(np.int64)
    N = vertex_normals(W, F)
    Wc = W - W.mean(0)
    sgn = 1.0 if np.einsum("ij,ij->i", Wc[F[:, 0]], np.cross(Wc[F[:, 1]], Wc[F[:, 2]])).sum() > 0 else -1.0
    tree = cKDTree(W)
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(to_polydata(W, F))
    loc.BuildLocator()

    names, off = [str(n) for n in g["branch_names"]], g["branch_offsets"]
    branches = []
    for i, nm in enumerate(names):
        out = clean_branch(g["branch_points"][off[i]:off[i + 1]].astype(float), W, N, sgn, tree, loc)
        if out is not None:
            branches.append((nm, out[0], out[1]))
    X, R, B, G, slices, links = build_graph(branches)

    inl = g["cap_centers"][g["cap_kinds"] == "inlet"].astype(float)
    src = sorted({int(cKDTree(X).query(c)[1]) for c in inl})
    din = dijkstra(G, indices=src, min_only=True)
    fork = choose_fork(X, R, B, G, slices, links, din, a)
    if fork is None:
        print(f"[{model}] no suitable fork found ({len(links)} junctions looked at)")
        return None

    r = fork["r_par"]
    scale = a.sim_radius / r
    up, down, child = fork["up"], fork["down"], fork["child"]
    start = int(up[min(np.searchsorted(fork["s_up"], a.start_up * r), len(up) - 1)])
    tA = int(down[min(np.searchsorted(fork["s_dn"], a.t_near * r), len(down) - 1)])
    tB = int(child[min(np.searchsorted(fork["s_ch"], min(a.t_near * r, 0.85 * fork["s_ch"][-1])), len(child) - 1)])
    tC = int(down[min(np.searchsorted(fork["s_dn"], min(a.t_far * r, 0.9 * fork["s_dn"][-1])), len(down) - 1)])
    targets = [tA, tB, tC]

    dJ = dijkstra(G, indices=fork["j"])
    reg = np.nonzero(dJ <= a.region_radii * r)[0]                # region = everything within reach of the fork
    remap_n = -np.ones(len(X), int)
    remap_n[reg] = np.arange(len(reg))
    dT = dijkstra(G, indices=targets)[:, reg]                    # distance along the vessel to each target
    dS, pred = dijkstra(G, indices=start, return_predecessors=True)

    # flow direction at each region node: along its branch, towards increasing distance from the inlet
    flow = np.zeros((len(X), 3))
    for i, (s0, s1) in slices.items():
        t = tangents(X[s0:s1])
        sign = np.sign(np.gradient(np.where(np.isfinite(din[s0:s1]), din[s0:s1], 0.0)))
        sign[sign == 0] = 1.0
        flow[s0:s1] = t * smooth(sign, 9)[:, None]
    flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-9)

    # the target is a diseased patch ON THE VESSEL WALL (not floating in the lumen): the wall point of the target
    # cross-section, on a fixed side so that it is reproducible
    wall_t, inward = [], []
    for t in targets:
        cand = np.array(tree.query_ball_point(X[t], 1.8 * R[t]))
        rel = W[cand] - X[t]
        slab = np.abs(rel @ flow[t]) < 0.35 * R[t]
        cand, rel = (cand[slab], rel[slab]) if slab.sum() >= 3 else (cand, rel)
        u = np.cross(flow[t], [0.0, 0.0, 1.0])
        u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([1.0, 0.0, 0.0])
        radial = rel - np.outer(rel @ flow[t], flow[t])
        w = cand[np.argmax(radial @ u / np.maximum(np.linalg.norm(radial, axis=1), 1e-9))]
        wall_t.append(W[w])
        inward.append((X[t] - W[w]) / np.linalg.norm(X[t] - W[w]))
    wall_t, inward = np.array(wall_t), np.array(inward)

    dn, jn = cKDTree(X[reg]).query(W)                            # wall around the region
    near = dn <= 2.0 * R[reg][jn] + 0.02
    remap = -np.ones(len(W), int)
    remap[near] = np.arange(near.sum())
    fsel = F[near[F].all(1)]
    origin = X[start]
    S = lambda p: (p - origin) * scale

    out = os.path.join(out_root, model)
    os.makedirs(out, exist_ok=True)
    bnames = [branches[i][0] for i in range(len(branches))]
    np.savez_compressed(
        os.path.join(out, "region.npz"),
        model=np.array(model), scale=scale, origin_cm=origin, parent_radius_cm=r,
        nodes=S(X[reg]).astype(np.float32), node_radius=(R[reg] * scale).astype(np.float32),
        node_flow=flow[reg].astype(np.float32), node_branch=B[reg].astype(np.int32), branch_names=np.array(bnames),
        node_dist_to_target=(dT * scale).astype(np.float32), node_dist_from_start=(dS[reg] * scale).astype(np.float32),
        node_dist_from_fork=(dJ[reg] * scale).astype(np.float32), region_limit=a.region_radii * r * scale,
        wall_points=S(W[near]).astype(np.float32), wall_normals=(sgn * N[near]).astype(np.float32),
        wall_faces=remap[fsel].astype(np.int32),
        start_point=S(X[start]), start_dir=flow[start], start_node=remap_n[start],
        fork_point=S(X[fork["j"]]), fork_node=remap_n[fork["j"]],
        target_points=S(wall_t), target_inward=inward, target_centre_points=S(X[targets]),
        target_nodes=remap_n[targets], target_radius=np.array([0.8 * R[t] * scale for t in targets]),
        target_names=np.array(["T1 daughter A", "T2 daughter B", "T3 deep in A"]),
        target_path_length=np.array([dS[t] * scale for t in targets]))

    paths = []
    for t in targets:                                            # centreline path start -> target, for the picture
        p, k = [t], t
        while k != start and pred[k] >= 0:
            k = pred[k]
            p.append(k)
        paths.append(np.array(p[::-1]))
    plot(model, g, X, R, B, reg, flow, scale, origin, start, fork, targets, wall_t, paths, dS, S(W[near]), remap[fsel],
         bnames, os.path.join(out, "region.png"), a.net_faces)

    row = dict(model=model, parent_branch=bnames[B[fork["j"]]], daughter_A=bnames[B[down[-1]]],
               daughter_B=bnames[B[child[-1]]], parent_radius_cm=r, daughter_A_radius_cm=fork["rA"],
               daughter_B_radius_cm=fork["rB"], daughter_B_over_parent=fork["rB"] / r, scale_units_per_cm=float(scale),
               start_to_fork=float(dS[fork["j"]] * scale), **{f"path_to_T{k + 1}": float(dS[t] * scale) for k, t in enumerate(targets)},
               **{f"radius_at_T{k + 1}": float(R[t] * scale) for k, t in enumerate(targets)},
               region_nodes=int(len(reg)), wall_points=int(near.sum()), junctions_in_graph=len(links))
    print(f"[{model}] fork {row['parent_branch']} -> A {row['daughter_A']} (r {fork['rA'] * scale:.0f}) / B {row['daughter_B']} "
          f"(r {fork['rB'] * scale:.0f}); start->fork {row['start_to_fork']:.0f}, paths to T1/T2/T3 "
          f"{row['path_to_T1']:.0f}/{row['path_to_T2']:.0f}/{row['path_to_T3']:.0f} units; {near.sum()} wall points")
    return row


# ----------------------------------------------------------------------------- drawing
def plot(model, g, X, R, B, reg, flow, scale, origin, start, fork, targets, wall_t, paths, dS, Wn, Fn, bnames, path, net_faces):
    S = lambda p: (p - origin) * scale
    fig = plt.figure(figsize=(19, 6.8))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    L, LF = g["light_points"].astype(float), g["light_faces"].astype(int)
    net(ax, L, LF, net_faces, 0.20)
    ax.scatter(*X[reg].T, s=3, c="#1f4e9c", depthshade=False, label="region used")
    for c in g["cap_centers"][g["cap_kinds"] == "inlet"]:
        ax.scatter(*c, s=70, c="#1a9850", edgecolors="k", linewidths=0.5, depthshade=False)
    cube(ax, L)
    ax.set_title("whole vessel (cm): green = inlet", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = fig.add_subplot(1, 3, 2, projection="3d")
    net(ax, Wn, Fn, 3 * net_faces, 0.30)
    col = ["#d95f02", "#7570b3", "#e7298a"]
    for k, p in enumerate(paths):
        ax.plot(*S(X[p]).T, color=col[k], lw=2.2, label=f"path to T{k + 1}")
    q = reg[::max(1, len(reg) // 45)]
    ax.quiver(*S(X[q]).T, *flow[q].T, length=14, color="#2b8cbe", linewidth=0.8, arrow_length_ratio=0.45)
    ax.scatter(*S(X[start]), s=140, c="#1a9850", edgecolors="k", depthshade=False, label="swarm start")
    ax.scatter(*S(X[fork["j"]]), s=110, c="k", marker="X", depthshade=False, label="fork")
    for k, t in enumerate(targets):
        ax.scatter(*S(wall_t[k]), s=230, c=col[k], marker="*", edgecolors="k", depthshade=False)
        ax.plot(*np.stack([S(X[t]), S(wall_t[k])]).T, color=col[k], lw=1.2, ls=":")
        ax.text(*S(wall_t[k]), f"  T{k + 1}", fontsize=11, weight="bold")
    allp = np.concatenate([S(X[p]) for p in paths])
    cube(ax, allp)
    nrm = np.linalg.svd(allp - allp.mean(0), full_matrices=False)[2][2]   # look straight at the plane of the fork
    if nrm[2] < 0:
        nrm = -nrm
    ax.view_init(elev=float(np.degrees(np.arcsin(np.clip(nrm[2], -1, 1)))), azim=float(np.degrees(np.arctan2(nrm[1], nrm[0]))))
    ax.set_title("region (simulation units): netted wall, flow arrows, start, fork, targets on the wall", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = fig.add_subplot(1, 3, 3)
    for k, p in enumerate(paths):
        ax.plot(dS[p] * scale, R[p] * scale, color=col[k], lw=2, label=f"start -> T{k + 1}  ({dS[p[-1]] * scale:.0f} units)")
    ax.axvline(dS[fork["j"]] * scale, color="k", ls="--", lw=1, label="fork")
    ax.set(xlabel="distance from the start along the vessel (simulation units)", ylabel="vessel radius (simulation units)",
           title="radius along each path", ylim=(0, max(30, 1.15 * max((R[p] * scale).max() for p in paths))))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle(f"{model}: fork region  |  parent '{bnames[B[fork['j']]]}'  ->  A '{bnames[B[fork['down'][-1]]]}'  /  "
                 f"B '{bnames[B[fork['child'][-1]]]}'", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", default=r"D:\VMR\geometry")
    ap.add_argument("--out", default=r"D:\VMR\regions")
    ap.add_argument("--only", default=None)
    ap.add_argument("--sim-radius", type=float, default=15.0, help="parent vessel radius in simulation units")
    ap.add_argument("--start-up", type=float, default=12.0, help="start this many parent radii upstream of the fork")
    ap.add_argument("--t-near", type=float, default=15.0, help="T1 / T2 this many radii past the fork")
    ap.add_argument("--t-far", type=float, default=30.0, help="T3 this many radii past the fork (daughter A)")
    ap.add_argument("--min-up", type=float, default=8.0)
    ap.add_argument("--min-a", type=float, default=20.0)
    ap.add_argument("--min-b", type=float, default=12.0)
    ap.add_argument("--min-ratio", type=float, default=0.45, help="thinnest daughter radius / parent radius")
    ap.add_argument("--region-radii", type=float, default=40.0)
    ap.add_argument("--net-faces", type=int, default=7000)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.geometry, "*", "geometry.npz")))
    if a.only:
        files = [f for f in files if a.only in f]
    if not files:
        raise SystemExit(f"no geometry.npz found under {a.geometry}")
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in (build(f, a.out, a) for f in files) if r]
    if rows:
        with open(os.path.join(a.out, "regions_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("saved", os.path.join(a.out, "regions_summary.csv"))


if __name__ == "__main__":
    main()
