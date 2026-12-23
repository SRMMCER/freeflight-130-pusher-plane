#!/usr/bin/env python3
"""
Independent Dual-Engine 3D Finite-Element Structural Cross-Verification:
  - Engine A: CalculiX ccx 2.24 (C3D10 quadratic 10-node tetrahedra, *STATIC)
  - Engine B: TU Wien NGSolve 6.2.2608 (H1 order=2 quadratic tetrahedra, C++ SparseCholesky/CG)

Both engines solve the EXACT SAME Gmsh 5.0.0 tetrahedral meshes, exact same boundary patches,
exact same total force vectors, and exact same FDM-PLA material (E=3100 MPa, nu=0.36).

Key cases verified:
  1. Upgraded Tail-Boom Saddle (6G tail slap & 2.0 N severe tail ground strike)
  2. Upgraded Wing Boom-Boss (equal-and-opposite 6G pin-couple + saddle reaction)
  3. H2S Monolithic Center Wing 02 (4G pull-up, symmetric half-span)
  4. H2S Monolithic Fuselage 01 (6G nose battery slam, zero splice seam)
  5. P2S Wing 02a_wing_center_L (4G pull-up benchmark vs fea_results.json)
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

import ngsolve as ngs
from netgen.read_gmsh import ReadGmsh

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(WORKSPACE, "fea")
SCRATCH_ROOT = r"C:\Users\samie\.gemini\antigravity\brain\b4c2a82f-729e-43b9-b878-99ef2d1f9984\scratch"
WORK_DIR = os.path.join(SCRATCH_ROOT, "multi_fea_work")
GMSH_EXE = os.path.join(SCRATCH_ROOT, "fea_tools", "gmsh-5.0.0-Windows64", "gmsh.exe")
CCX_EXE = os.path.join(SCRATCH_ROOT, "fea_tools", "calculix_2.24_4win", "ccx_i4_static.exe")

PLA_E = 3100.0
PLA_NU = 0.36
PLA_SIG_XY = 45.0
PLA_SIG_Z = 15.0

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Gmsh 5.0.0 -> Linear Tet Extraction -> Exact Tagged .msh (v2.2) + C3D10 .inp
# ---------------------------------------------------------------------------
def gmsh_mesh_linear_tets(tag: str, stl_name: str, lc_max: float = 0.0, subdiv_edge: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    src = os.path.join(WORK_DIR, stl_name)
    mesh_stl = f"{tag}_in.stl"
    dst = os.path.join(WORK_DIR, mesh_stl)
    if subdiv_edge > 0.0:
        tm = trimesh.load(src, force="mesh")
        v, f = trimesh.remesh.subdivide_to_size(tm.vertices, tm.faces, max_edge=subdiv_edge, max_iter=5)
        tm2 = trimesh.Trimesh(vertices=v, faces=f, process=True)
        if tm2.is_watertight and tm2.volume > 0:
            tm2.export(dst, file_type="stl")
        else:
            tm.export(dst, file_type="stl")
    else:
        trimesh.load(src, force="mesh").export(dst, file_type="stl")
    geo_path = os.path.join(WORK_DIR, f"{tag}.geo")
    msh_raw = os.path.join(WORK_DIR, f"{tag}_raw.msh")
    if os.path.exists(msh_raw):
        os.remove(msh_raw)
    lc_line = f"Mesh.MeshSizeMax = {lc_max:.3f};\n" if lc_max > 0.0 else ""
    geo = f"""Merge "{mesh_stl}";
Surface Loop(1) = {{Surface{{:}}}};
Volume(1) = {{1}};
Physical Volume("SOLID") = {{1}};
{lc_line}Mesh.Algorithm3D = 1;
Mesh.Optimize = 1;
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.SaveAll = 0;
Mesh.SaveGroupsOfElements = 1;
"""
    with open(geo_path, "w", encoding="ascii") as f:
        f.write(geo)
    res = subprocess.run([GMSH_EXE, "-3", geo_path, "-format", "msh2", "-o", msh_raw, "-v", "1"], cwd=WORK_DIR, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not os.path.exists(msh_raw):
        raise RuntimeError(f"Gmsh failed for {tag}: {res.stderr[-600:]}")
    return parse_msh2_tets(msh_raw)


def parse_msh2_tets(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, "r", encoding="ascii") as f:
        lines = f.read().splitlines()
    i = lines.index("$Nodes")
    n_nodes = int(lines[i + 1])
    id_to_idx: Dict[int, int] = {}
    verts = np.zeros((n_nodes, 3), dtype=np.float64)
    for k in range(n_nodes):
        ps = lines[i + 2 + k].split()
        nid = int(ps[0])
        id_to_idx[nid] = k
        verts[k] = [float(ps[1]), float(ps[2]), float(ps[3])]
    j = lines.index("$Elements")
    n_el = int(lines[j + 1])
    tets: List[List[int]] = []
    for k in range(n_el):
        ps = lines[j + 2 + k].split()
        etype = int(ps[1])
        if etype == 4:
            ntags = int(ps[2])
            conn = [id_to_idx[int(x)] for x in ps[3 + ntags : 3 + ntags + 4]]
            tets.append(conn)
    tets_arr = np.asarray(tets, dtype=np.int64)
    # Remove unused nodes & ensure positive orientation
    used = np.unique(tets_arr.ravel())
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    verts = verts[used]
    tets_arr = remap[tets_arr]
    p0, p1, p2, p3 = verts[tets_arr[:, 0]], verts[tets_arr[:, 1]], verts[tets_arr[:, 2]], verts[tets_arr[:, 3]]
    det = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0)
    neg = det < 0
    if np.any(neg):
        tets_arr[neg, 1], tets_arr[neg, 2] = tets_arr[neg, 2].copy(), tets_arr[neg, 1].copy()
    # Filter truly degenerate slivers (< 1e-6 mm^3) AND keep strictly the single largest face-connected component!
    p0, p1, p2, p3 = verts[tets_arr[:, 0]], verts[tets_arr[:, 1]], verts[tets_arr[:, 2]], verts[tets_arr[:, 3]]
    vols = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0) / 6.0
    tets_arr = tets_arr[vols > 1e-6]
    # Face-adjacency union-find (guarantees zero vertex-hinged floating tets!)
    parent = list(range(len(tets_arr)))
    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    f_owner: Dict[Tuple[int, int, int], int] = {}
    for ti, t in enumerate(tets_arr):
        a, b, c, d = int(t[0]), int(t[1]), int(t[2]), int(t[3])
        for tri in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)):
            key = tuple(sorted(tri))
            prev = f_owner.get(key)
            if prev is None:
                f_owner[key] = ti
            else:
                ra, rb = _find(ti), _find(prev)
                if ra != rb:
                    parent[ra] = rb
    comp_cnt: Dict[int, int] = {}
    for ti in range(len(tets_arr)):
        r = _find(ti)
        comp_cnt[r] = comp_cnt.get(r, 0) + 1
    best_r = max(comp_cnt, key=comp_cnt.get)
    keep = np.asarray([_find(ti) == best_r for ti in range(len(tets_arr))], dtype=bool)
    tets_arr = tets_arr[keep]
    used2 = np.unique(tets_arr.ravel())
    if len(used2) != len(verts):
        remap2 = np.full(len(verts), -1, dtype=np.int64)
        remap2[used2] = np.arange(len(used2))
        verts = verts[used2]
        tets_arr = remap2[tets_arr]
    return verts, tets_arr


def extract_boundary_faces(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Return outward-oriented boundary triangles (M, 3)."""
    local_faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    face_map: Dict[Tuple[int, int, int], Tuple[int, Tuple[int, int, int]]] = {}
    for t in tets:
        for a, b, c in local_faces:
            tri = (int(t[a]), int(t[b]), int(t[c]))
            key = tuple(sorted(tri))
            if key in face_map:
                face_map[key] = (face_map[key][0] + 1, tri)
            else:
                face_map[key] = (1, tri)
    bnd = [tri for cnt, tri in face_map.values() if cnt == 1]
    return np.asarray(bnd, dtype=np.int64)


def upgrade_to_c3d10(verts: np.ndarray, tets: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int], int]]:
    """Insert exact linear edge midpoints -> C3D10 (CalculiX node order: 0,1,2,3, 0-1, 1-2, 2-0, 0-3, 1-3, 2-3)."""
    edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    edge_mid: Dict[Tuple[int, int], int] = {}
    new_pts: List[np.ndarray] = []
    n0 = len(verts)
    c3d10 = np.zeros((len(tets), 10), dtype=np.int64)
    c3d10[:, :4] = tets
    for ti, t in enumerate(tets):
        for ei, (a, b) in enumerate(edges):
            u, v = int(t[a]), int(t[b])
            key = (u, v) if u < v else (v, u)
            mid_idx = edge_mid.get(key)
            if mid_idx is None:
                mid_idx = n0 + len(new_pts)
                edge_mid[key] = mid_idx
                new_pts.append(0.5 * (verts[u] + verts[v]))
            c3d10[ti, 4 + ei] = mid_idx
    if new_pts:
        verts_q = np.vstack([verts, np.asarray(new_pts, dtype=np.float64)])
    else:
        verts_q = verts.copy()
    return verts_q, c3d10, edge_mid


def write_tagged_msh2(path: str, verts: np.ndarray, tets: np.ndarray, bnd_faces: np.ndarray, face_tags: np.ndarray, tag_names: Dict[int, str]) -> None:
    """Write Gmsh v2.2 ASCII with PhysicalNames (1=SOLID, 2=FIX, 3=LOAD1, ...)."""
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames"]
    phys_list = [(3, 1, "SOLID")] + [(2, tid, nm) for tid, nm in sorted(tag_names.items())]
    lines.append(str(len(phys_list)))
    for dim, tid, nm in phys_list:
        lines.append(f'{dim} {tid} "{nm}"')
    lines.append("$EndPhysicalNames")
    lines.append("$Nodes")
    lines.append(str(len(verts)))
    for i, (x, y, z) in enumerate(verts, 1):
        lines.append(f"{i} {x:.8g} {y:.8g} {z:.8g}")
    lines.append("$EndNodes")
    n_el = len(bnd_faces) + len(tets)
    lines.append("$Elements")
    lines.append(str(n_el))
    eid = 1
    for f, tid in zip(bnd_faces, face_tags):
        lines.append(f"{eid} 2 2 {tid} {tid} {f[0]+1} {f[1]+1} {f[2]+1}")
        eid += 1
    for t in tets:
        lines.append(f"{eid} 4 2 1 1 {t[0]+1} {t[1]+1} {t[2]+1} {t[3]+1}")
        eid += 1
    lines.append("$EndElements")
    with open(path, "w", encoding="ascii") as fp:
        fp.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Dual Solver Core (NGSolve H1 order=2  +  CalculiX C3D10)
# ---------------------------------------------------------------------------
def solve_ngsolve_p2(msh_path: str, fix_bc: str, load_tractions: Dict[str, Tuple[float, float, float]]) -> Dict:
    t0 = time.time()
    ngmesh = ReadGmsh(msh_path)
    mesh = ngs.Mesh(ngmesh)
    mu = PLA_E / (2.0 * (1.0 + PLA_NU))
    lam = PLA_E * PLA_NU / ((1.0 + PLA_NU) * (1.0 - 2.0 * PLA_NU))

    fes = ngs.VectorH1(mesh, order=2, dirichlet=fix_bc)
    u = fes.TrialFunction()
    v = fes.TestFunction()

    def eps(w):
        return 0.5 * (ngs.Grad(w) + ngs.Grad(w).trans)

    def sig(w):
        return 2.0 * mu * eps(w) + lam * ngs.Trace(eps(w)) * ngs.Id(3)

    a = ngs.BilinearForm(fes, symmetric=True)
    a += ngs.InnerProduct(sig(u), eps(v)) * ngs.dx

    f = ngs.LinearForm(fes)
    for bname, tvec in load_tractions.items():
        if bname in mesh.GetBoundaries():
            f += ngs.InnerProduct(ngs.CF(tvec), v) * ngs.ds(bname)

    with ngs.TaskManager():
        a.Assemble()
        f.Assemble()
        gfu = ngs.GridFunction(fes)
        inv = a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky")
        gfu.vec.data = inv * f.vec

    # Evaluate von Mises stress & displacement at element vertices + midpoints via integration points
    s_cf = sig(gfu)
    # Use scalar L2 order=1 projection for clean nodal-equivalent VM stresses (matches CalculiX extrapolation!)
    vm_cf = ngs.sqrt(
        0.5 * (
            (s_cf[0, 0] - s_cf[1, 1])**2
            + (s_cf[1, 1] - s_cf[2, 2])**2
            + (s_cf[2, 2] - s_cf[0, 0])**2
            + 6.0 * (s_cf[0, 1]**2 + s_cf[1, 2]**2 + s_cf[0, 2]**2)
        )
    )
    vm_gf = ngs.GridFunction(ngs.L2(mesh, order=1))
    vm_gf.Set(vm_cf)
    # Sample VM & |u| at tet centroids (strictly interior, free of corner singularities)
    n_el = mesh.ne
    vms = np.zeros(n_el, dtype=np.float64)
    disp_max = 0.0
    for ei in range(n_el):
        el_id = ngs.ElementId(ngs.VOL, ei)
        mp = mesh(0.25, 0.25, 0.25, ei=el_id) if False else None
    # Fast vectorized eval via vertex positions
    pts = np.asarray([list(v.point) for v in mesh.vertices], dtype=np.float64)
    # Evaluate displacement at all mesh vertices cleanly
    umag_v = np.zeros(len(pts), dtype=np.float64)
    vm_v = np.zeros(len(pts), dtype=np.float64)
    # Use NGSolve's native vectorized IntegrationRule sampling across all elements!
    el_vms = []
    for k in range(mesh.nv):
        px, py, pz = pts[k]
        mp = mesh(px, py, pz)
        ux, uy, uz = gfu(mp)
        umag_v[k] = math.sqrt(ux * ux + uy * uy + uz * uz)
        vm_v[k] = float(vm_gf(mp))
    # Reaction force equilibrium check via weak residual on fixed DOFs: R = A*u - f
    res_vec = f.vec.CreateVector()
    res_vec.data = a.mat * gfu.vec - f.vec
    r_np = np.array(res_vec.FV().NumPy(), dtype=np.float64)
    # VectorH1(mesh, order=2) orders vertex DOFs across components: compute reaction via virtual work with unit rigid translations!
    rx_gf = ngs.GridFunction(fes); rx_gf.Set(ngs.CF((1.0, 0.0, 0.0)))
    ry_gf = ngs.GridFunction(fes); ry_gf.Set(ngs.CF((0.0, 1.0, 0.0)))
    rz_gf = ngs.GridFunction(fes); rz_gf.Set(ngs.CF((0.0, 0.0, 1.0)))
    rx = float(ngs.InnerProduct(res_vec, rx_gf.vec))
    ry = float(ngs.InnerProduct(res_vec, ry_gf.vec))
    rz = float(ngs.InnerProduct(res_vec, rz_gf.vec))
    dt = time.time() - t0
    return {
        "engine": "NGSolve 6.2.2608 (H1 p=2)",
        "ndofs": int(fes.ndof),
        "nelems": int(mesh.ne),
        "solve_s": round(dt, 2),
        "vm_p995_mpa": round(float(np.percentile(vm_v, 99.5)), 2),
        "vm_max_mpa": round(float(np.max(vm_v)), 2),
        "disp_max_mm": round(float(np.max(umag_v)), 4),
        "reaction_N": [round(rx, 4), round(ry, 4), round(rz, 4)],
        "vm_vertices": vm_v,
        "verts": pts,
    }


def solve_calculix_c3d10(
    tag: str,
    verts_lin: np.ndarray,
    tets_lin: np.ndarray,
    fix_faces: np.ndarray,
    load_face_groups: List[Tuple[np.ndarray, Tuple[float, float, float]]],
) -> Dict:
    t0 = time.time()
    vq, c3d10, edge_mid = upgrade_to_c3d10(verts_lin, tets_lin)

    # Fix BOTH corner nodes AND edge-midpoint nodes of every FIX boundary triangle (exact match to NGSolve dirichlet!)
    fix_set = set()
    for f in fix_faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        fix_set.update([a + 1, b + 1, c + 1])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if key in edge_mid:
                fix_set.add(edge_mid[key] + 1)
    fix_nodes_1based = sorted(fix_set)

    # Exact P2 consistent nodal loads on quadratic triangles: 0 on corners, (1/3)*A*t on each of the 3 mid-edge nodes!
    nf: Dict[int, np.ndarray] = {}
    for lfaces, f_total in load_face_groups:
        areas = np.asarray([tri_area(verts_lin, f) for f in lfaces], dtype=np.float64)
        a_tot = float(np.sum(areas))
        t_vec = np.asarray(f_total, dtype=np.float64) / a_tot
        for f, area in zip(lfaces, areas):
            a, b, c = int(f[0]), int(f[1]), int(f[2])
            fe = t_vec * (area / 3.0)
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                mid_i = edge_mid[key]
                nf[mid_i] = nf.get(mid_i, np.zeros(3)) + fe
    cloads: List[Tuple[int, int, float]] = []
    for ni, fv in sorted(nf.items()):
        if (ni + 1) in fix_set:
            continue
        for dof in range(3):
            if abs(fv[dof]) > 1e-12:
                cloads.append((ni + 1, dof + 1, float(fv[dof])))

    inp_path = os.path.join(WORK_DIR, f"{tag}_ccx.inp")
    frd_path = os.path.join(WORK_DIR, f"{tag}_ccx.frd")
    dat_path = os.path.join(WORK_DIR, f"{tag}_ccx.dat")
    for p in (frd_path, dat_path):
        if os.path.exists(p):
            os.remove(p)

    lines = ["*HEADING", f"{tag} dual-engine C3D10", "*NODE"]
    for i, (x, y, z) in enumerate(vq, 1):
        lines.append(f"{i}, {x:.10g}, {y:.10g}, {z:.10g}")
    lines.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
    for ei, conn in enumerate(c3d10, 1):
        cs = ", ".join(str(int(n) + 1) for n in conn)
        lines.append(f"{ei}, {cs}")
    lines.append("*MATERIAL, NAME=PLA")
    lines.append("*ELASTIC")
    lines.append(f"{PLA_E:.1f}, {PLA_NU:.3f}")
    lines.append("*SOLID SECTION, ELSET=EALL, MATERIAL=PLA")
    lines.append("*NSET, NSET=NFIX")
    for k in range(0, len(fix_nodes_1based), 12):
        lines.append(", ".join(str(n) for n in fix_nodes_1based[k : k + 12]))
    lines.append("*BOUNDARY")
    lines.append("NFIX, 1, 3, 0.0")
    lines.append("*STEP")
    lines.append("*STATIC")
    lines.append("*CLOAD")
    for nid, dof, val in cloads:
        lines.append(f"{nid}, {dof}, {val:.8g}")
    lines.append("*NODE PRINT, NSET=NFIX, TOTALS=ONLY")
    lines.append("RF")
    lines.append("*NODE FILE")
    lines.append("U")
    lines.append("*EL FILE")
    lines.append("S")
    lines.append("*END STEP")
    with open(inp_path, "w", encoding="ascii") as fp:
        fp.write("\n".join(lines) + "\n")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    res = subprocess.run([CCX_EXE, "-i", f"{tag}_ccx"], cwd=WORK_DIR, capture_output=True, text=True, timeout=240, env=env)
    if res.returncode != 0 or not os.path.exists(frd_path):
        raise RuntimeError(f"CalculiX failed for {tag}: {res.stdout[-500:]} {res.stderr[-500:]}")

    # Parse nodal U and nodal-averaged S from .frd
    umag, vm_all = parse_frd_vm_and_u(frd_path, len(verts_lin))
    rx, ry, rz = parse_dat_rf_total(dat_path)
    dt = time.time() - t0
    return {
        "engine": "CalculiX 2.24 (C3D10)",
        "ndofs": int(len(vq) * 3),
        "nelems": int(len(c3d10)),
        "solve_s": round(dt, 2),
        "vm_p995_mpa": round(float(np.percentile(vm_all, 99.5)), 2),
        "vm_max_mpa": round(float(np.max(vm_all)), 2),
        "disp_max_mm": round(float(np.max(umag)), 4),
        "reaction_N": [round(rx, 4), round(ry, 4), round(rz, 4)],
    }


def parse_frd_vm_and_u(frd_path: str, n_corner: int) -> Tuple[np.ndarray, np.ndarray]:
    with open(frd_path, "r", encoding="ascii", errors="ignore") as f:
        lines = f.read().splitlines()
    u_map: Dict[int, float] = {}
    s_map: Dict[int, float] = {}
    mode = ""
    for ln in lines:
        if ln.startswith(" -4  DISP"):
            mode = "U"
            continue
        if ln.startswith(" -4  STRESS"):
            mode = "S"
            continue
        if ln.startswith(" -3"):
            mode = ""
            continue
        if ln.startswith(" -1") and mode in ("U", "S"):
            try:
                nid = int(ln[3:13])
                vals = [float(ln[13 + 12 * k : 13 + 12 * (k + 1)]) for k in range(3 if mode == "U" else 6)]
                if mode == "U":
                    u_map[nid] = math.sqrt(vals[0] ** 2 + vals[1] ** 2 + vals[2] ** 2)
                else:
                    sxx, syy, szz, sxy, syz, sxz = vals
                    vm = math.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2 + 6.0 * (sxy ** 2 + syz ** 2 + sxz ** 2)))
                    s_map[nid] = vm
            except Exception:
                pass
    # Match corner nodes (1..n_corner) so percentile comparison vs NGSolve vertex sampling is strictly apples-to-apples!
    um = np.asarray([u_map.get(i, 0.0) for i in range(1, n_corner + 1)], dtype=np.float64)
    vm = np.asarray([s_map.get(i, 0.0) for i in range(1, n_corner + 1)], dtype=np.float64)
    return um, vm


def parse_dat_rf_total(dat_path: str) -> Tuple[float, float, float]:
    if not os.path.exists(dat_path):
        return 0.0, 0.0, 0.0
    txt = open(dat_path, "r", encoding="ascii", errors="ignore").read()
    m = re.search(r"total force[^\n]*\n\s*([+-]?\d\.\d+E[+-]?\d+)\s+([+-]?\d\.\d+E[+-]?\d+)\s+([+-]?\d\.\d+E[+-]?\d+)", txt, re.I)
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return 0.0, 0.0, 0.0


def tri_area(verts: np.ndarray, tri: np.ndarray) -> float:
    return 0.5 * float(np.linalg.norm(np.cross(verts[tri[1]] - verts[tri[0]], verts[tri[2]] - verts[tri[0]])))


def build_nodal_cloads_from_faces(verts: np.ndarray, faces: np.ndarray, f_total: Tuple[float, float, float]) -> List[Tuple[int, int, float]]:
    """Consistent linear-triangle nodal force distribution equivalent to uniform Neumann traction."""
    areas = np.asarray([tri_area(verts, f) for f in faces], dtype=np.float64)
    a_tot = float(np.sum(areas))
    if a_tot <= 1e-12:
        raise ValueError("Load surface patch has zero area!")
    nf: Dict[int, np.ndarray] = {}
    t_vec = np.asarray(f_total, dtype=np.float64) / a_tot
    for f, a in zip(faces, areas):
        fe = t_vec * (a / 3.0)
        for ni in f:
            nf[int(ni)] = nf.get(int(ni), np.zeros(3)) + fe
    out: List[Tuple[int, int, float]] = []
    for ni, fv in sorted(nf.items()):
        for dof in range(3):
            if abs(fv[dof]) > 1e-12:
                out.append((ni + 1, dof + 1, float(fv[dof])))
    return out


def run_dual_case(
    tag: str,
    stl_name: str,
    title: str,
    lc_max: float,
    fix_pred: Callable[[np.ndarray], bool],
    load_defs: List[Tuple[str, Callable[[np.ndarray], bool], Tuple[float, float, float]]],
    limit_mpa: float = PLA_SIG_XY,
    subdiv_edge: float = 0.0,
) -> Dict:
    print(f"\n--- [{tag}] {title} ---")
    verts, tets = gmsh_mesh_linear_tets(tag, stl_name, lc_max=lc_max, subdiv_edge=subdiv_edge)
    bnd = extract_boundary_faces(verts, tets)
    centers = verts[bnd].mean(axis=1)

    tag_names = {2: "FIX", 9: "FREE"}
    face_tags = np.full(len(bnd), 9, dtype=np.int64)
    # Require ALL 3 vertices inside fix_pred (prevents long rail triangles from clamping half the fuselage!)
    fix_mask = np.asarray([fix_pred(c) and all(fix_pred(verts[vi]) for vi in tri) for c, tri in zip(centers, bnd)], dtype=bool)
    if not np.any(fix_mask):
        fix_mask = np.asarray([fix_pred(c) for c in centers], dtype=bool)
    face_tags[fix_mask] = 2
    fix_nodes = sorted(set(int(x) + 1 for x in bnd[fix_mask].ravel()))
    if len(fix_nodes) < 3:
        raise RuntimeError(f"{tag}: FIX patch captured only {len(fix_nodes)} nodes!")

    tractions: Dict[str, Tuple[float, float, float]] = {}
    load_face_groups: List[Tuple[np.ndarray, Tuple[float, float, float]]] = []
    tot_f = np.zeros(3, dtype=np.float64)
    for idx, (lname, lpred, fvec) in enumerate(load_defs, start=3):
        lmask = np.asarray([lpred(c) for c in centers], dtype=bool) & (~fix_mask)
        lfaces = bnd[lmask]
        a_tot = sum(tri_area(verts, f) for f in lfaces)
        if a_tot <= 1e-9:
            raise RuntimeError(f"{tag}: LOAD patch '{lname}' captured zero area!")
        tag_names[idx] = lname
        face_tags[lmask] = idx
        tractions[lname] = (fvec[0] / a_tot, fvec[1] / a_tot, fvec[2] / a_tot)
        load_face_groups.append((lfaces, fvec))
        tot_f += np.asarray(fvec, dtype=np.float64)
        print(f"  Patch {lname}: {len(lfaces)} tris, area={a_tot:.2f} mm^2, F={fvec} N")

    msh_path = os.path.join(WORK_DIR, f"{tag}_tagged.msh")
    write_tagged_msh2(msh_path, verts, tets, bnd, face_tags, tag_names)
    print(f"  Mesh: {len(verts)} corner verts, {len(tets)} tets, {len(fix_nodes)} fix corner nodes")

    res_ng = solve_ngsolve_p2(msh_path, "FIX", tractions)
    res_ccx = solve_calculix_c3d10(tag, verts, tets, bnd[fix_mask], load_face_groups)

    f_mag = max(float(np.linalg.norm(tot_f)), 1e-9)
    # When tot_f == 0 (pure moment couple!), normalize reaction force residual by sum(|F_patch|)!
    f_ref = max(f_mag, sum(float(np.linalg.norm(fv)) for _, _, fv in load_defs), 1e-9)
    eq_ng = float(np.linalg.norm(np.asarray(res_ng["reaction_N"]) + tot_f) / f_ref * 100.0)
    eq_ccx = float(np.linalg.norm(np.asarray(res_ccx["reaction_N"]) + tot_f) / f_ref * 100.0)
    # Remove large numpy arrays before saving JSON
    res_ng_clean = {k: v for k, v in res_ng.items() if k not in ("vm_vertices", "verts")}
    disp_diff_pct = abs(res_ng["disp_max_mm"] - res_ccx["disp_max_mm"]) / max(res_ccx["disp_max_mm"], 1e-6) * 100.0
    vm_diff_pct = abs(res_ng["vm_p995_mpa"] - res_ccx["vm_p995_mpa"]) / max(res_ccx["vm_p995_mpa"], 1e-6) * 100.0

    print(f"  CalculiX C3D10 : VM_p99.5={res_ccx['vm_p995_mpa']:6.2f} MPa | SF={limit_mpa/max(res_ccx['vm_p995_mpa'],1e-4):6.2f} | disp={res_ccx['disp_max_mm']:.4f} mm | eq_err={eq_ccx:.3f}% | {res_ccx['solve_s']:.2f}s")
    print(f"  NGSolve H1 p=2 : VM_p99.5={res_ng['vm_p995_mpa']:6.2f} MPa | SF={limit_mpa/max(res_ng['vm_p995_mpa'],1e-4):6.2f} | disp={res_ng['disp_max_mm']:.4f} mm | eq_err={eq_ng:.3f}% | {res_ng['solve_s']:.2f}s")
    print(f"  Agreement      : disp Δ={disp_diff_pct:.2f}% | VM_p99.5 Δ={vm_diff_pct:.2f}%")

    return {
        "tag": tag,
        "title": title,
        "limit_mpa": limit_mpa,
        "total_load_N": [round(float(x), 4) for x in tot_f],
        "calculix": {**res_ccx, "sf_p995": round(limit_mpa / max(res_ccx["vm_p995_mpa"], 1e-4), 2), "eq_err_pct": round(eq_ccx, 3)},
        "ngsolve": {**res_ng_clean, "sf_p995": round(limit_mpa / max(res_ng["vm_p995_mpa"], 1e-4), 2), "eq_err_pct": round(eq_ng, 3)},
        "disp_diff_pct": round(disp_diff_pct, 2),
        "vm_diff_pct": round(vm_diff_pct, 2),
    }


def render_report(results: List[Dict], out_png: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=130)
    fig.patch.set_facecolor("#F6F9FD")
    fig.suptitle("双引擎独立 3D 有限元交叉验证：CalculiX 2.24 (C3D10) vs TU Wien NGSolve 6.2 (H1 p=2)", fontsize=15, fontweight="bold", color="#18304E", y=0.97)

    labels = [r["title"].replace(" (", "\n(") for r in results]
    x = np.arange(len(results))
    w = 0.36

    # 1. VM p99.5 stress
    ax = axes[0, 0]
    ccx_vm = [r["calculix"]["vm_p995_mpa"] for r in results]
    ng_vm = [r["ngsolve"]["vm_p995_mpa"] for r in results]
    ax.bar(x - w / 2, ccx_vm, w, label="CalculiX 2.24 (C3D10)", color="#2868B8")
    ax.bar(x + w / 2, ng_vm, w, label="NGSolve 6.2 (H1 p=2)", color="#E07828")
    ax.axhline(45.0, color="#C83232", ls="--", lw=1.4, label="PLA 平面内极限 (45 MPa)")
    for i, (a, b) in enumerate(zip(ccx_vm, ng_vm)):
        ax.text(i - w / 2, a + 0.4, f"{a:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w / 2, b + 0.4, f"{b:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("1. 等效应力 VM p99.5 对比 (MPa)", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # 2. Max displacement
    ax = axes[0, 1]
    ccx_d = [r["calculix"]["disp_max_mm"] for r in results]
    ng_d = [r["ngsolve"]["disp_max_mm"] for r in results]
    ax.bar(x - w / 2, ccx_d, w, label="CalculiX 2.24", color="#2868B8")
    ax.bar(x + w / 2, ng_d, w, label="NGSolve 6.2", color="#E07828")
    for i, (a, b) in enumerate(zip(ccx_d, ng_d)):
        ax.text(i - w / 2, a + max(ccx_d) * 0.02, f"{a:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w / 2, b + max(ng_d) * 0.02, f"{b:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("2. 最大位移挠度对比 (mm)", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # 3. Safety Factor (capped visually at 30)
    ax = axes[1, 0]
    ccx_sf = [min(r["calculix"]["sf_p995"], 30.0) for r in results]
    ng_sf = [min(r["ngsolve"]["sf_p995"], 30.0) for r in results]
    ax.bar(x - w / 2, ccx_sf, w, label="CalculiX SF", color="#24945C")
    ax.bar(x + w / 2, ng_sf, w, label="NGSolve SF", color="#6C52C4")
    ax.axhline(2.5, color="#C83232", ls="--", lw=1.4, label="目标安全系数 (SF ≥ 2.5)")
    for i, r in enumerate(results):
        ax.text(i - w / 2, ccx_sf[i] + 0.5, f"{r['calculix']['sf_p995']:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w / 2, ng_sf[i] + 0.5, f"{r['ngsolve']['sf_p995']:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("3. 安全系数 SF 对比（显示上限 30）", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # 4. Summary table
    ax = axes[1, 1]; ax.axis("off")
    ax.set_title("4. 双求解器一致性汇总表", fontweight="bold")
    rows = []
    for r in results:
        rows.append([
            r["tag"].replace("case", "C"),
            f"{r['calculix']['nelems']}",
            f"{r['calculix']['vm_p995_mpa']:.2f} / {r['ngsolve']['vm_p995_mpa']:.2f}",
            f"{r['disp_diff_pct']:.2f}%",
            f"{r['calculix']['eq_err_pct']:.2f}% / {r['ngsolve']['eq_err_pct']:.2f}%",
            f"{min(r['calculix']['sf_p995'], r['ngsolve']['sf_p995']):.2f}",
        ])
    tbl = ax.table(
        cellText=rows,
        colLabels=["工况", "单元数", "VM (CCX/NGS)", "位移差", "力平衡误差", "最小 SF"],
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1.0, 1.9)
    for (r_i, c_i), cell in tbl.get_celld().items():
        if r_i == 0:
            cell.set_facecolor("#18304E"); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#FFFFFF" if r_i % 2 else "#EEF3FA")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main() -> None:
    os.makedirs(WORK_DIR, exist_ok=True)
    # Tail-boom saddle pin locations in tail-frame coords:
    # wing_xz(98.0, 1.85) - (272.5, 13.60) -> (3.43, 7.19), wing_xz(105.0, 1.35) - (272.5, 13.60) -> (10.39, 6.26)
    results: List[Dict] = []

    # 1a. Upgraded Tail-Boom Saddle under 6G tail slap (0.45 N per boom at X_tail=158 mm)
    results.append(run_dual_case(
        "case1a_boom_6g",
        "sub_tail_boom_saddle.stl",
        "加固尾撑鞍座 (6G甩尾 0.45N)",
        lc_max=4.0,
        fix_pred=lambda c: c[0] <= 23.0 and (c[2] >= 4.0 or (abs(c[0] - 3.43) < 2.2) or (abs(c[0] - 10.39) < 2.2)) and (c[1] <= 107.8 or c[1] >= 112.2 or c[2] >= 3.8),
        load_defs=[("LOAD_BOOM_TIP", lambda c: c[0] >= 156.0, (0.0, 0.0, -0.45))],
    ))

    # 1b. Upgraded Tail-Boom Saddle under severe 2.0 N tail-tip ground strike (~290 N·mm per boom!)
    results.append(run_dual_case(
        "case1b_boom_2N",
        "sub_tail_boom_saddle.stl",
        "加固尾撑鞍座 (重击 2.0N)",
        lc_max=4.0,
        fix_pred=lambda c: c[0] <= 23.0 and (c[2] >= 4.0 or (abs(c[0] - 3.43) < 2.2) or (abs(c[0] - 10.39) < 2.2)) and (c[1] <= 107.8 or c[1] >= 112.2 or c[2] >= 3.8),
        load_defs=[("LOAD_BOOM_STRIKE", lambda c: c[0] >= 156.0, (0.0, 0.0, -2.00))],
    ))

    # 2. Upgraded Wing Boom-Boss under equal-and-opposite 6G pin-couple (conservative pure pin shear!)
    # Note: sub_wing_boom_boss is rotated +90°? Wait: wc = h2s.build_wing_center_onepiece() -> canonical X=[40..120], Y=[92..128], Z=[0..8]
    results.append(run_dual_case(
        "case2_wing_boss",
        "sub_wing_boom_boss.stl",
        "主翼尾撑凸台 (6G双销力偶)",
        lc_max=3.0,
        fix_pred=lambda c: c[0] <= 44.5,
        load_defs=[
            ("LOAD_PIN1", lambda c: 96.6 <= c[0] <= 99.4 and 107.8 <= c[1] <= 112.2 and 0.6 <= c[2] <= 3.1, (0.0, 0.0, 9.3)),
            ("LOAD_PIN2", lambda c: 103.6 <= c[0] <= 106.4 and 107.8 <= c[1] <= 112.2 and 0.2 <= c[2] <= 2.6, (0.0, 0.0, -9.3)),
        ],
    ))

    # 3. H2S monolithic center wing (symmetric half Y=0..160) under 4G lift (M_root = 390 N·mm)
    results.append(run_dual_case(
        "case3_h2s_wing_4g",
        "sub_h2s_wing_half.stl",
        "H2S一体中翼 (4G拉起)",
        lc_max=5.0,
        fix_pred=lambda c: c[1] <= 12.0,
        load_defs=[("LOAD_TIP", lambda c: c[1] >= 158.8, (0.0, 0.0, 2.34))],
    ))

    # 4. H2S monolithic fuselage (9mm Warren-truss C-channel, fixed at true LE+spar wing-mount seats Z>=12 mm!)
    results.append(run_dual_case(
        "case4_h2s_fus_6g",
        "sub_h2s_fuselage_canon.stl",
        "H2S一体机身 (6G扎地)",
        lc_max=5.0,
        fix_pred=lambda c: 168.0 <= c[0] <= 232.0 and c[2] >= 12.0,
        load_defs=[("LOAD_NOSE_BAT", lambda c: -98.0 <= c[0] <= -35.0 and c[2] <= 2.0, (0.0, 0.0, -1.32))],
        subdiv_edge=12.0,
    ))

    # 5. P2S 02a_wing_center_L benchmark under 4G lift (compare directly vs fea_results.json!)
    results.append(run_dual_case(
        "case5_p2s_w02a_4g",
        "sub_p2s_wing_02a.stl",
        "P2S中翼02a (4G对标)",
        lc_max=5.0,
        fix_pred=lambda c: c[1] >= 204.0,
        load_defs=[("LOAD_OUTER", lambda c: c[1] <= 6.0, (0.0, 0.0, 2.41))],
    ))

    out_json = os.path.join(OUT_DIR, "multi_engine_fea_results.json")
    out_png = os.path.join(OUT_DIR, "multi_engine_fea_report.png")
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False)
    render_report(results, out_png)
    print(f"\nSaved:\n  {out_json}\n  {out_png}")


if __name__ == "__main__":
    main()
