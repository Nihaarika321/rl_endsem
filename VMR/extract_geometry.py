"""
extract_geometry.py  --  Phase 1: pull the vessel geometry out of the downloaded VMR (SimVascular) models.

For every model folder under --root (e.g. D:\\VMR\\0073_H_CORO_H\\0073_H_CORO_H) it reads
    Models/<id>.vtp + Models/<id>.mdl   surface mesh and the list of faces (wall / caps)
    Paths/*.pth                         centrelines of every branch
and writes to <out>/<model>/
    geometry.npz        wall mesh (full + light version for drawing), centrelines with radius, inlets, outlets
    summary.json        sizes, units check, per-branch length and radius
    branches.csv        one row per branch (length, mean / min / max radius)
    vessel_net.png      "netted" see-through render of the wall with centrelines, inlet(s) and outlets
plus <out>/all_models_summary.csv.

Only the WALL is kept (the flat caps that close the inlet/outlets are removed), so the inside is empty.
Radius along a centreline = distance from the centreline point to the nearest wall point.

Install once:   pip install vtk scipy numpy matplotlib
Run:            python extract_geometry.py --root D:\\VMR --out D:\\VMR\\geometry
                python extract_geometry.py --root D:\\VMR --out D:\\VMR\\geometry --only 0073_H_CORO_H
"""

import argparse
import csv
import glob
import json
import os
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import vtk
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy


# ----------------------------------------------------------------------------- reading
def read_vtp(path):
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    return r.GetOutput()


def polydata_arrays(pd):
    pts = vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64)
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(pd)
    tri.Update()
    pd = tri.GetOutput()
    polys = pd.GetPolys()
    if hasattr(polys, "GetConnectivityArray"):                  # newer vtk
        faces = vtk_to_numpy(polys.GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    else:
        faces = vtk_to_numpy(polys.GetData()).reshape(-1, 4)[:, 1:].astype(np.int64)
    return pd, pts, faces


def sv_xml(path):
    """SimVascular files have two top-level elements (<format/> then the real one); wrap them so XML parses."""
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    i = txt.find("?>")
    body = txt[i + 2:] if txt.lstrip().startswith("<?xml") and i >= 0 else txt
    return ET.fromstring("<root>" + body + "</root>")


def read_mdl_faces(path):
    """{face id: (name, type)} from the SimVascular .mdl file; type is 'wall' or 'cap'."""
    out = {}
    for f in sv_xml(path).iter("face"):
        out[int(f.get("id"))] = (f.get("name"), f.get("type"))
    return out


def read_pth(path):
    """Centreline of one branch: points (N,3) and unit tangents (N,3)."""
    root = sv_xml(path)
    pos, tan = [], []
    for pp in root.iter("path_point"):
        p, t = pp.find("pos"), pp.find("tangent")
        pos.append([float(p.get(k)) for k in "xyz"])
        tan.append([float(t.get(k)) for k in "xyz"] if t is not None else [0, 0, 0])
    return np.array(pos, float), np.array(tan, float)


def decimate(pd, target_faces):
    n = pd.GetNumberOfPolys()
    if n <= target_faces:
        return pd
    d = vtk.vtkQuadricDecimation()
    d.SetInputData(pd)
    d.SetTargetReduction(1.0 - target_faces / n)
    d.Update()
    return d.GetOutput()


def subset(pd, cell_mask):
    """New polydata holding only the cells where cell_mask is True."""
    ids = vtk.vtkIdTypeArray()
    for i in np.nonzero(cell_mask)[0]:
        ids.InsertNextValue(int(i))
    node = vtk.vtkSelectionNode()
    node.SetFieldType(vtk.vtkSelectionNode.CELL)
    node.SetContentType(vtk.vtkSelectionNode.INDICES)
    node.SetSelectionList(ids)
    sel = vtk.vtkSelection()
    sel.AddNode(node)
    ex = vtk.vtkExtractSelection()
    ex.SetInputData(0, pd)
    ex.SetInputData(1, sel)
    ex.Update()
    g = vtk.vtkGeometryFilter()
    g.SetInputData(ex.GetOutput())
    g.Update()
    c = vtk.vtkCleanPolyData()
    c.SetInputData(g.GetOutput())
    c.Update()
    return c.GetOutput()


# ----------------------------------------------------------------------------- one model
def find_model_dirs(root):
    """Folders that contain both Models/ and Paths/ (handles the doubled folder name from unzipping)."""
    out = []
    for d, sub, _ in os.walk(root):
        if "Models" in sub and "Paths" in sub:
            out.append(d)
            sub[:] = []
    return sorted(out)


def process(model_dir, out_root, light_faces, net_faces):
    name = os.path.basename(model_dir.rstrip("\\/"))
    vtps = sorted(glob.glob(os.path.join(model_dir, "Models", "*.vtp")))
    mdls = sorted(glob.glob(os.path.join(model_dir, "Models", "*.mdl")))
    if not vtps or not mdls:
        print(f"[{name}] no Models/*.vtp or *.mdl, skipped")
        return None
    pd, pts, faces = polydata_arrays(read_vtp(vtps[0]))
    face_info = read_mdl_faces(mdls[0])
    cd = pd.GetCellData()
    fid_arr = cd.GetArray("ModelFaceID") or cd.GetArray("CapID")
    if fid_arr is None:
        print(f"[{name}] surface has no ModelFaceID array, skipped")
        return None
    fid = vtk_to_numpy(fid_arr).astype(int)

    wall_ids = [i for i, (_, t) in face_info.items() if t == "wall"]
    wall_mask = np.isin(fid, wall_ids)
    wall_pd = subset(pd, wall_mask)
    _, wpts, wfaces = polydata_arrays(wall_pd)

    # caps: inlet(s) and outlets, each as centre + equivalent radius (from the cap area)
    tri_area = 0.5 * np.linalg.norm(np.cross(pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]]), axis=1)
    tri_cent = pts[faces].mean(1)
    caps = []
    for i, (nm, t) in sorted(face_info.items()):
        m = fid == i
        if t != "cap" or not m.any():
            continue
        a = tri_area[m].sum()
        c = (tri_cent[m] * tri_area[m][:, None]).sum(0) / a
        caps.append(dict(name=nm, kind="inlet" if nm.lower().startswith(("inflow", "inlet")) else "outlet",
                         center=c.tolist(), radius=float(np.sqrt(a / np.pi)), area=float(a)))

    # inlets by the simulation files (Simulations/*/mesh-complete/mesh-surfaces/inflow*.vtp), because the cap
    # names in the .mdl do not always say which cap is the inflow (the cerebral models name caps by artery)
    for f in sorted(glob.glob(os.path.join(model_dir, "Simulations", "*", "mesh-complete", "mesh-surfaces", "inflow*.vtp"))):
        try:
            _, ip, ifc = polydata_arrays(read_vtp(f))
        except Exception as e:
            print(f"[{name}] could not read {os.path.basename(f)}: {e}")
            continue
        if len(ifc) == 0:
            continue
        ia = 0.5 * np.linalg.norm(np.cross(ip[ifc[:, 1]] - ip[ifc[:, 0]], ip[ifc[:, 2]] - ip[ifc[:, 0]]), axis=1)
        ic = (ip[ifc].mean(1) * ia[:, None]).sum(0) / ia.sum()
        ir = float(np.sqrt(ia.sum() / np.pi))
        near = [(np.linalg.norm(np.array(c["center"]) - ic), c) for c in caps]
        if near and min(near, key=lambda t: t[0])[0] < 1.5 * ir:
            min(near, key=lambda t: t[0])[1]["kind"] = "inlet"
        else:
            caps.append(dict(name=os.path.splitext(os.path.basename(f))[0], kind="inlet", center=ic.tolist(),
                             radius=ir, area=float(ia.sum())))
    if not any(c["kind"] == "inlet" for c in caps):
        print(f"[{name}] WARNING: no inlet identified (cap names: {[c['name'] for c in caps]})")

    # centrelines + radius = distance to the nearest wall point
    tree = cKDTree(wpts)
    branches = []
    for p in sorted(glob.glob(os.path.join(model_dir, "Paths", "*.pth"))):
        try:
            pos, tan = read_pth(p)
        except Exception as e:
            print(f"[{name}] could not read {os.path.basename(p)}: {e}")
            continue
        if len(pos) < 2:
            continue
        seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        rad = tree.query(pos)[0]
        branches.append(dict(name=os.path.splitext(os.path.basename(p))[0], points=pos, tangents=tan, s=s, radius=rad))
    if not branches:
        print(f"[{name}] no readable Paths/*.pth, skipped")
        return None

    light_pd = decimate(wall_pd, light_faces)
    _, lpts, lfaces = polydata_arrays(light_pd)
    net_pd = decimate(wall_pd, net_faces)
    _, npts, nfaces = polydata_arrays(net_pd)

    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    lo, hi = wpts.min(0), wpts.max(0)
    np.savez_compressed(
        os.path.join(out, "geometry.npz"),
        wall_points=wpts.astype(np.float32), wall_faces=wfaces.astype(np.int32),
        light_points=lpts.astype(np.float32), light_faces=lfaces.astype(np.int32),
        branch_names=np.array([b["name"] for b in branches]),
        branch_offsets=np.cumsum([0] + [len(b["points"]) for b in branches]),
        branch_points=np.concatenate([b["points"] for b in branches]).astype(np.float32),
        branch_tangents=np.concatenate([b["tangents"] for b in branches]).astype(np.float32),
        branch_s=np.concatenate([b["s"] for b in branches]).astype(np.float32),
        branch_radius=np.concatenate([b["radius"] for b in branches]).astype(np.float32),
        cap_names=np.array([c["name"] for c in caps]), cap_kinds=np.array([c["kind"] for c in caps]),
        cap_centers=np.array([c["center"] for c in caps], np.float32).reshape(-1, 3),
        cap_radii=np.array([c["radius"] for c in caps], np.float32), model_name=np.array(name),
        bbox_min=lo, bbox_max=hi)

    rows = [dict(model=name, branch=b["name"], n_points=len(b["points"]), length=float(b["s"][-1]),
                 radius_mean=float(b["radius"].mean()), radius_min=float(b["radius"].min()),
                 radius_max=float(b["radius"].max())) for b in branches]
    with open(os.path.join(out, "branches.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = dict(
        model=name, surface_file=vtps[0], wall_points=int(len(wpts)), wall_faces=int(len(wfaces)),
        cap_faces_removed=int((~wall_mask).sum()), bbox_min=lo.tolist(), bbox_max=hi.tolist(),
        size=(hi - lo).tolist(), n_branches=len(branches), n_inlets=sum(c["kind"] == "inlet" for c in caps),
        n_outlets=sum(c["kind"] == "outlet" for c in caps), caps=caps,
        total_centreline_length=float(sum(r["length"] for r in rows)),
        radius_min=float(min(r["radius_min"] for r in rows)), radius_max=float(max(r["radius_max"] for r in rows)),
        units_note="coordinates are in the model's own units (VMR models are normally in cm)")
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)

    render(name, npts, nfaces, branches, caps, os.path.join(out, "vessel_net.png"))
    print(f"[{name}] wall {len(wfaces)} faces ({(~wall_mask).sum()} cap faces removed), {len(branches)} branches, "
          f"{summary['n_inlets']} inlet(s) {[c['name'] for c in caps if c['kind'] == 'inlet']}, "
          f"{summary['n_outlets']} outlets, size {np.round(hi - lo, 1)}  ->  {out}")
    return dict(model=name, wall_faces=len(wfaces), branches=len(branches), inlets=summary["n_inlets"],
                outlets=summary["n_outlets"], size_x=float(hi[0] - lo[0]), size_y=float(hi[1] - lo[1]),
                size_z=float(hi[2] - lo[2]), total_centreline_length=summary["total_centreline_length"],
                radius_min=summary["radius_min"], radius_max=summary["radius_max"])


# ----------------------------------------------------------------------------- drawing
def render(name, pts, faces, branches, caps, path):
    """Netted, see-through wall + centrelines, two views side by side."""
    fig = plt.figure(figsize=(16, 8))
    lo, hi = pts.min(0), pts.max(0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2
    cmap = plt.get_cmap("tab20")
    for k, (elev, azim) in enumerate([(20, -60), (20, 30)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        mesh = Poly3DCollection(pts[faces], facecolor=(0.80, 0.15, 0.15, 0.04), edgecolor=(0.55, 0.10, 0.10, 0.28),
                                linewidth=0.25)
        ax.add_collection3d(mesh)
        for i, b in enumerate(branches):
            p = b["points"]
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=cmap(i % 20), lw=1.6, label=b["name"] if k == 0 else None)
        for c in caps:
            x, y, z = c["center"]
            if c["kind"] == "inlet":
                ax.scatter([x], [y], [z], s=90, c="#1a9850", marker="o", edgecolors="k", linewidths=0.6,
                           depthshade=False, label="inlet" if k == 0 and c is next(q for q in caps if q["kind"] == "inlet") else None)
            else:
                ax.scatter([x], [y], [z], s=22, c="#2166ac", marker="s", depthshade=False)
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half, mid[1] + half)
        ax.set_zlim(mid[2] - half, mid[2] + half)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.set_title(f"view {k + 1}", fontsize=10)
    fig.legend(loc="lower center", ncol=min(8, len(branches) + 1), fontsize=7, frameon=False)
    fig.suptitle(f"{name}: vessel wall (netted, caps removed), centrelines, inlet (green), outlets (blue)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\VMR")
    ap.add_argument("--out", default=r"D:\VMR\geometry")
    ap.add_argument("--only", default=None, help="process only model folders whose name contains this text")
    ap.add_argument("--light-faces", type=int, default=40000, help="faces in the light mesh saved for later 3D drawing")
    ap.add_argument("--net-faces", type=int, default=7000, help="faces in the netted PNG (fewer = coarser net)")
    a = ap.parse_args()

    dirs = [d for d in find_model_dirs(a.root) if os.path.abspath(d) != os.path.abspath(a.out)]
    if a.only:
        dirs = [d for d in dirs if a.only in os.path.basename(d)]
    if not dirs:
        raise SystemExit(f"no model folders (with Models/ and Paths/) found under {a.root}")
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in (process(d, a.out, a.light_faces, a.net_faces) for d in dirs) if r]
    if rows:
        with open(os.path.join(a.out, "all_models_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("saved", os.path.join(a.out, "all_models_summary.csv"))


if __name__ == "__main__":
    main()
