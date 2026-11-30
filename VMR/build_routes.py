"""
build_routes.py  --  Phase 1b: turn each extracted vessel model into one navigation route (Option 1).

For every model in --geometry (output of extract_geometry.py) it
  1. takes one main branch (see ROUTES below, or --branch MODEL=NAME),
  2. drops the parts of the hand-drawn path that lie outside the vessel or inside a much wider parent vessel,
  3. re-centres the path inside the lumen (rays cast across the vessel, centre of the hits) and measures the radius,
  4. picks the most curved window of the branch, --window-radii vessel radii long (the whole branch is 100-200
     radii long, far too long for one episode),
  5. places the swarm start and 3 target positions (40 / 65 / 90 % of the window by default),
  6. rescales to simulation units so that the median vessel radius is --sim-radius (15, the old channel half-width).

Writes to <out>/<model>/
    route.npz     everything the 3D environment needs, in simulation units (centreline, radius, wall points + normals
                  around the route, start, targets, scale)
    route.png     whole vessel with the route marked + zoom on the route window + radius profile
and <out>/routes_summary.csv.

Run:  python build_routes.py --geometry D:\\VMR\\geometry --out D:\\VMR\\routes
      python build_routes.py --geometry D:\\VMR\\geometry --out D:\\VMR\\routes --branch 0066_H_CORO_H=RCA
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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

ROUTES = {                       # model -> branch used as the route (a long main vessel fed by the inlet)
    "0050_H_CERE_H": "LVA",
    "0051_H_CERE_H": "RVA",
    "0052_H_CERE_H": "RVA",
    "0053_H_CERE_H": "RightVertebralArtery",
    "0066_H_CORO_H": "LAD",
    "0073_H_CORO_H": "lc1",
}


# ----------------------------------------------------------------------------- geometry helpers
def to_polydata(points, faces):
    pd = vtk.vtkPolyData()
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(points, np.float64), deep=True))
    pd.SetPoints(vp)
    ca = vtk.vtkCellArray()
    conn = numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces, np.int64).ravel(), deep=True)
    try:                                                         # newer vtk: offsets + connectivity
        offs = numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(faces) + 1, 3, dtype=np.int64), deep=True)
        ca.SetData(offs, conn)
    except (AttributeError, TypeError):
        cells = np.hstack([np.full((len(faces), 1), 3, np.int64), faces.astype(np.int64)]).ravel()
        ca.SetCells(len(faces), numpy_to_vtkIdTypeArray(cells, deep=True))
    pd.SetPolys(ca)
    return pd


def vertex_normals(points, faces):
    fn = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    n = np.zeros_like(points)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def tangents(p):
    t = np.gradient(p, axis=0)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def arclen(p):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def resample(p, n):
    s = arclen(p)
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, p[:, k]) for k in range(3)], 1)


def smooth(x, w):
    if w < 3:
        return x
    w = w | 1
    pad = w // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)])
    k = np.ones(w) / w
    if x.ndim == 1:
        return np.convolve(xp, k, mode="valid")
    return np.stack([np.convolve(xp[:, j], k, mode="valid") for j in range(x.shape[1])], 1)


def perp_frame(t):
    a = np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(t, a)
    u /= np.linalg.norm(u)
    return u, np.cross(t, u)


def recentre(p, obb, reach, n_rays=24, iters=4):
    """Move each path point to the centre of the vessel cross-section; return new points, radius, hit fraction."""
    ang = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    hit_pts, ids = vtk.vtkPoints(), vtk.vtkIdList()
    p = p.copy()
    rad, frac = np.zeros(len(p)), np.zeros(len(p))
    for _ in range(iters):
        t = tangents(p)
        for i in range(len(p)):
            u, v = perp_frame(t[i])
            hits = []
            for a in ang:
                d = np.cos(a) * u + np.sin(a) * v
                hit_pts.Reset()
                a0 = [float(x) for x in p[i]]
                obb.IntersectWithLine(a0, [float(x) for x in p[i] + reach * d], 0.0, hit_pts, ids)
                if hit_pts.GetNumberOfPoints():                  # nearest hit along the ray
                    h = np.array([hit_pts.GetPoint(q) for q in range(hit_pts.GetNumberOfPoints())])
                    hits.append(h[np.argmin(np.linalg.norm(h - p[i], axis=1))])
            if len(hits) < n_rays // 2:
                frac[i] = len(hits) / n_rays
                continue
            h = np.array(hits)
            dist = np.linalg.norm(h - p[i], axis=1)
            keep = dist < 2.5 * np.median(dist)                  # rays that escaped into a side branch
            c = h[keep].mean(0)
            p[i] = p[i] + (c - p[i]) - np.dot(c - p[i], t[i]) * t[i]
            rad[i] = np.linalg.norm(h[keep] - p[i], axis=1).mean()
            frac[i] = keep.mean()
        p = smooth(p, 5)
    return p, rad, frac


# ----------------------------------------------------------------------------- one model
def build(gfile, out_root, a, branch_override):
    g = np.load(gfile)
    model = str(g["model_name"]) if "model_name" in g else os.path.basename(os.path.dirname(gfile))
    names = [str(n) for n in g["branch_names"]]
    branch = branch_override.get(model, ROUTES.get(model))
    if branch not in names:
        print(f"[{model}] branch '{branch}' not found; available: {names}")
        return None
    off = g["branch_offsets"]
    i = names.index(branch)
    P = g["branch_points"][off[i]:off[i + 1]].astype(float)
    W, F = g["wall_points"].astype(float), g["wall_faces"].astype(np.int64)
    N = vertex_normals(W, F)
    Wc = W - W.mean(0)                                           # sign so that normals point out of the lumen
    sgn = 1.0 if np.einsum("ij,ij->i", Wc[F[:, 0]], np.cross(Wc[F[:, 1]], Wc[F[:, 2]])).sum() > 0 else -1.0
    tree = cKDTree(W)
    obb = vtk.vtkStaticCellLocator()
    obb.SetDataSet(to_polydata(W, F))
    obb.BuildLocator()

    # 1. direction: start at the end nearer to an inlet
    inl = g["cap_centers"][g["cap_kinds"] == "inlet"].astype(float)
    if len(inl) and np.linalg.norm(inl - P[-1], axis=1).min() < np.linalg.norm(inl - P[0], axis=1).min():
        P = P[::-1]

    # 2. keep the part inside this vessel: inside the wall, and not in a much wider parent vessel
    P = resample(P, max(len(P), int(arclen(P)[-1] / 0.02)))
    d, j = tree.query(P)
    sd = sgn * np.einsum("ij,ij->i", P - W[j], N[j])            # negative = inside the vessel
    inside = sd < 0
    r_med = np.median(d[inside]) if inside.any() else np.median(d)
    valid = inside & (d < 4.0 * r_med)
    runs, s0 = [], None
    for k, vld in enumerate(np.append(valid, False)):
        if vld and s0 is None:
            s0 = k
        if not vld and s0 is not None:
            runs.append((s0, k))
            s0 = None
    if not runs:
        print(f"[{model}] no part of '{branch}' lies inside the vessel")
        return None
    lo, hi = max(runs, key=lambda r: r[1] - r[0])
    P = P[lo:hi]

    # 3. re-centre and measure the radius
    P, R, frac = recentre(P, obb, reach=8.0 * r_med)
    good = (frac > 0.6) & (R > 0)
    R = np.interp(np.arange(len(P)), np.nonzero(good)[0], R[good])
    R = smooth(R, max(3, int(0.3 / 0.02)))
    s = arclen(P)
    r_route = float(np.median(R))

    # 4. most curved window whose radius stays even (no junction with a wider vessel, no pinch)
    P = smooth(P, max(3, int(r_route / 0.02)))
    s = arclen(P)
    step = max(1, int(r_route / 0.02))                           # measure turning on a ~1-radius spacing (no jitter)
    Tc = tangents(smooth(P, 2 * step)[::step])
    turn_c = np.concatenate([[0.0], np.cumsum(np.arccos(np.clip(np.einsum("ij,ij->i", Tc[:-1], Tc[1:]), -1, 1)))])
    cum = np.interp(np.arange(len(P)), np.arange(len(P))[::step], turn_c)
    margin = 0.03 * s[-1]
    Lw = min(a.window_radii * r_route, 0.9 * s[-1])
    best, best_val = None, -1
    while best is None and Lw > 8 * r_route:
        for k in range(0, len(s), 2):
            if s[k] < margin or s[k] + Lw > s[-1] - margin:
                continue
            e = min(np.searchsorted(s, s[k] + Lw), len(s) - 1)
            med = np.median(R[k:e])
            ok = good[k:e].mean() > 0.85 and R[k:e].min() > 0.55 * med and R[k:e].max() < 1.7 * med
            if ok and cum[e] - cum[k] > best_val:
                best, best_val = (k, e), cum[e] - cum[k]
        if best is None:
            Lw *= 0.8
    if best is None:
        k = np.searchsorted(s, (s[-1] - Lw) / 2)
        best = (k, min(np.searchsorted(s, s[k] + Lw), len(s) - 1))
    k0, k1 = best
    Pw, Rw = resample(P[k0:k1 + 1], a.points), None
    sw = arclen(Pw)
    Rw = np.interp(sw, s[k0:k1 + 1] - s[k0], R[k0:k1 + 1])
    r_win = float(np.median(Rw))

    # 5-6. simulation units, start, targets, wall around the window
    scale = a.sim_radius / r_win
    origin = Pw[0]
    box_lo, box_hi = Pw.min(0) - 6 * r_win, Pw.max(0) + 6 * r_win
    near = np.all((W >= box_lo) & (W <= box_hi), axis=1)
    remap = -np.ones(len(W), int)
    remap[near] = np.arange(near.sum())
    fsel = F[near[F].all(1)]
    C = (Pw - origin) * scale
    Sv = arclen(C)
    Tn = tangents(C)
    fr = [float(x) for x in a.targets.split(",")]
    tgt_idx = [int(np.searchsorted(Sv, f * Sv[-1])) for f in fr]
    start_idx = int(np.searchsorted(Sv, a.start_frac * Sv[-1]))

    out = os.path.join(out_root, model)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(
        os.path.join(out, "route.npz"),
        model=np.array(model), branch=np.array(branch), scale=scale, origin_cm=origin,
        centre=C.astype(np.float32), tangent=Tn.astype(np.float32), s=Sv.astype(np.float32),
        radius=(Rw * scale).astype(np.float32),
        wall_points=((W[near] - origin) * scale).astype(np.float32), wall_normals=(sgn * N[near]).astype(np.float32),
        wall_faces=remap[fsel].astype(np.int32),
        start_index=start_idx, start_point=C[start_idx], target_indices=np.array(tgt_idx),
        target_points=C[tgt_idx], target_fractions=np.array(fr),
        target_radius=np.array([0.5 * Rw[t] * scale for t in tgt_idx]))

    plot(model, branch, g, P, s, R, k0, k1, C, Sv, Rw * scale, start_idx, tgt_idx, (W[near] - origin) * scale,
         remap[fsel], origin, os.path.join(out, "route.png"), a.net_faces)
    row = dict(model=model, branch=branch, branch_length_cm=float(s[-1]), branch_radius_cm=r_route,
               window_length_cm=float(sw[-1]), window_radius_cm=r_win, window_radius_min_cm=float(Rw.min()),
               window_radius_max_cm=float(Rw.max()), window_turning_deg=float(np.degrees(best_val)) if best_val > 0 else 0.0,
               scale_units_per_cm=float(scale), sim_length=float(Sv[-1]), sim_radius_median=float(a.sim_radius),
               sim_radius_min=float(Rw.min() * scale), sim_radius_max=float(Rw.max() * scale),
               start_s=float(Sv[start_idx]), **{f"target{n + 1}_s": float(Sv[t]) for n, t in enumerate(tgt_idx)},
               wall_points_near_route=int(near.sum()))
    print(f"[{model}] {branch}: branch {s[-1]:.1f} cm (r {r_route:.2f} cm) -> window {sw[-1]:.1f} cm, turning "
          f"{row['window_turning_deg']:.0f} deg, sim length {Sv[-1]:.0f}, radius {row['sim_radius_min']:.0f}-"
          f"{row['sim_radius_max']:.0f} units, {near.sum()} wall points")
    return row


# ----------------------------------------------------------------------------- drawing
def net(ax, pts, faces, max_faces, alpha_edge=0.30):
    if len(faces) > max_faces:
        faces = faces[np.random.default_rng(0).choice(len(faces), max_faces, replace=False)]
    ax.add_collection3d(Poly3DCollection(pts[faces], facecolor=(0.80, 0.15, 0.15, 0.04),
                                         edgecolor=(0.55, 0.10, 0.10, alpha_edge), linewidth=0.25))


def cube(ax, pts):
    lo, hi = pts.min(0), pts.max(0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.05
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))


def plot(model, branch, g, P, s, R, k0, k1, C, Sv, Rsim, si, ti, Wn, Fn, origin, path, net_faces):
    fig = plt.figure(figsize=(18, 6.5))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    L, LF = g["light_points"].astype(float), g["light_faces"].astype(int)
    net(ax, L, LF, net_faces, 0.22)
    ax.plot(*P.T, color="#888888", lw=1.2, label=f"branch {branch}")
    ax.plot(*P[k0:k1 + 1].T, color="#1f4e9c", lw=3, label="route window")
    for c in g["cap_centers"][g["cap_kinds"] == "inlet"]:
        ax.scatter(*c, s=70, c="#1a9850", edgecolors="k", linewidths=0.5, depthshade=False)
    cube(ax, L)
    ax.set_title("whole vessel (cm): green = inlet", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = fig.add_subplot(1, 3, 2, projection="3d")
    net(ax, Wn, Fn, 2 * net_faces, 0.35)
    ax.plot(*C.T, color="#1f4e9c", lw=1.5, label="centreline")
    ax.scatter(*C[si], s=120, c="#1a9850", marker="o", edgecolors="k", depthshade=False, label="swarm start")
    for n, t in enumerate(ti):
        ax.scatter(*C[t], s=170, c="#f1a340", marker="*", edgecolors="k", depthshade=False,
                   label="targets 1-3" if n == 0 else None)
        ax.text(*C[t], f"  T{n + 1}", fontsize=10, weight="bold")
    cube(ax, C)
    ax.set_title("route window (simulation units), netted wall", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    ax = fig.add_subplot(1, 3, 3)
    ax.plot(Sv, Rsim, color="#1f4e9c", lw=2)
    ax.axvline(Sv[si], color="#1a9850", ls="--", label="start")
    for n, t in enumerate(ti):
        ax.axvline(Sv[t], color="#f1a340", ls="--", label="targets" if n == 0 else None)
    ax.set(xlabel="distance along the route (simulation units)", ylabel="vessel radius (simulation units)",
           title="radius along the route", ylim=(0, max(30, Rsim.max() * 1.15)))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle(f"{model}: route on branch '{branch}'", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", default=r"D:\VMR\geometry")
    ap.add_argument("--out", default=r"D:\VMR\routes")
    ap.add_argument("--branch", action="append", default=[], help="MODEL=BRANCH to override the default route")
    ap.add_argument("--window-radii", type=float, default=40.0, help="route window length in vessel radii")
    ap.add_argument("--sim-radius", type=float, default=15.0, help="median vessel radius in simulation units")
    ap.add_argument("--targets", default="0.40,0.65,0.90", help="target positions as fractions of the window")
    ap.add_argument("--start-frac", type=float, default=0.04)
    ap.add_argument("--points", type=int, default=400, help="points on the saved centreline")
    ap.add_argument("--net-faces", type=int, default=7000)
    a = ap.parse_args()
    override = dict(b.split("=", 1) for b in a.branch)
    files = sorted(glob.glob(os.path.join(a.geometry, "*", "geometry.npz")))
    if not files:
        raise SystemExit(f"no geometry.npz found under {a.geometry}")
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in (build(f, a.out, a, override) for f in files) if r]
    if rows:
        with open(os.path.join(a.out, "routes_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("saved", os.path.join(a.out, "routes_summary.csv"))


if __name__ == "__main__":
    main()
