#!/usr/bin/env python3
"""
Genuine 3D Finite-Element Structural Validation Suite
Using Official Gmsh 5.0.0 (3D tetrahedral mesher) + CalculiX ccx 2.24 (*STATIC solver)
on the actual exported v1.3 STL parts!

Material: FDM-PLA (E = 3100 MPa, nu = 0.36, rho = 1.24e-9 tonne/mm^3)
  - XY in-plane limit : 45.0 MPa
  - Z-interlayer limit: 15.0 MPa
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STL_DIR = os.path.join(WORKSPACE, "stl")
OUT_DIR = os.path.join(WORKSPACE, "fea")

SCRATCH_ROOT = r"C:\Users\samie\.gemini\antigravity\brain\b4c2a82f-729e-43b9-b878-99ef2d1f9984\scratch"
GMSH_EXE = os.path.join(SCRATCH_ROOT, "fea_tools", "gmsh-5.0.0-Windows64", "gmsh.exe")
CCX_EXE = os.path.join(SCRATCH_ROOT, "fea_tools", "calculix_2.24_4win", "ccx_i4_static.exe")
WORK_DIR = os.path.join(SCRATCH_ROOT, "fea_work")

# PLA material properties (mm - N - tonne - s - MPa consistent units!)
PLA_E_MPA = 3100.0
PLA_NU = 0.36
PLA_RHO_T_MM3 = 1.24e-9
PLA_SIG_XY = 45.0
PLA_SIG_Z = 15.0

AUW_KG = 0.12636  # v1.3.2 zero-ballast real STL sum AUW incl. TP4056 + switch + extra wires (126.36 g)
G_ACC = 9.81


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for p in [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Gmsh 5.0.0 Volume Meshing (STL -> Clean 3D Solid Tet Mesh)
# ---------------------------------------------------------------------------
def mesh_stl_with_gmsh(
    stl_name: str,
    tag: str,
    lc_min: float,
    lc_max: float,
    order: int = 1,
    angle_deg: float = 40.0,
    subdiv_max_edge: float = 0.0,
    tol_delaunay: float = 0.0,
) -> Tuple[np.ndarray, str, List[Tuple[int, ...]]]:
    """Mesh a watertight STL into C3D4 (order=1) or C3D10 (order=2) solid tetrahedra via Gmsh CLI."""
    src = os.path.join(STL_DIR, stl_name)
    stl_ascii = os.path.join(WORK_DIR, f"{tag}.stl")
    if subdiv_max_edge > 0.0:
        tm = trimesh.load(src)
        v, f = trimesh.remesh.subdivide_to_size(tm.vertices, tm.faces, max_edge=subdiv_max_edge, max_iter=6)
        tm2 = trimesh.Trimesh(vertices=v, faces=f, process=True)
        if tm2.is_watertight and tm2.volume > 0:
            tm2.export(stl_ascii, file_type="stl")
        else:
            shutil.copyfile(src, stl_ascii)
    else:
        shutil.copyfile(src, stl_ascii)
    geo_path = os.path.join(WORK_DIR, f"{tag}.geo")
    inp_path = os.path.join(WORK_DIR, f"{tag}_gmsh.inp")
    if os.path.exists(inp_path):
        os.remove(inp_path)

    # Direct discrete STL -> 3D tet volume meshing (avoids CreateGeometry re-parametrization overlap on thin ribs!)
    # Mesh.SecondOrderLinear=1 places C3D10 mid-edge nodes on straight edges -> prevents curved-element negative Jacobians!
    tol_line = f"Mesh.ToleranceInitialDelaunay = {tol_delaunay:.1e};\n" if tol_delaunay > 0.0 else ""
    geo = f"""Merge "{tag}.stl";
{tol_line}Surface Loop(1) = {{Surface{{:}}}};
Volume(1) = {{1}};
Physical Volume("SOLID") = {{1}};
Mesh.Algorithm3D = 1;
Mesh.Optimize = 1;
Mesh.OptimizeNetgen = 0;
Mesh.ElementOrder = {order};
Mesh.SecondOrderIncomplete = {1 if order == 2 else 0};
Mesh.SecondOrderLinear = 1;
Mesh.SaveAll = 0;
Mesh.SaveGroupsOfElements = 1;
Mesh.SaveGroupsOfNodes = 0;
"""
    with open(geo_path, "w", encoding="ascii") as f:
        f.write(geo)

    t0 = time.time()
    res = subprocess.run(
        [GMSH_EXE, "-3", geo_path, "-format", "inp", "-o", inp_path, "-v", "2"],
        cwd=WORK_DIR,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if res.returncode != 0 or not os.path.exists(inp_path):
        # Fallback: ClassifySurfaces + CreateGeometry + Frontal/HXT (ideal for curved faceted propeller blades!)
        geo2 = f"""Merge "{tag}.stl";
Coherence Mesh;
ClassifySurfaces{{40 * Pi/180, 1, 0, 180 * Pi/180}};
CreateGeometry;
Surface Loop(1) = {{Surface{{:}}}};
Volume(1) = {{1}};
Physical Volume("SOLID") = {{1}};
Mesh.MeshSizeMin = {lc_min:.3f};
Mesh.MeshSizeMax = {lc_max:.3f};
Mesh.Algorithm3D = 1;
Mesh.Optimize = 1;
Mesh.ElementOrder = {order};
Mesh.SecondOrderIncomplete = {1 if order == 2 else 0};
Mesh.SecondOrderLinear = 1;
Mesh.SaveAll = 0;
Mesh.SaveGroupsOfElements = 1;
"""
        with open(geo_path, "w", encoding="ascii") as f:
            f.write(geo2)
        res = subprocess.run(
            [GMSH_EXE, "-3", geo_path, "-format", "inp", "-o", inp_path, "-v", "2"],
            cwd=WORK_DIR,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res.returncode != 0 or not os.path.exists(inp_path):
            # Final fallback: discrete Delaunay with coarse edge tolerance & Algorithm3D=4 (Frontal)
            geo3 = f"""Merge "{tag}.stl";
Surface Loop(1) = {{Surface{{:}}}};
Volume(1) = {{1}};
Physical Volume("SOLID") = {{1}};
Mesh.Algorithm3D = 4;
Mesh.Optimize = 1;
Mesh.ElementOrder = {order};
Mesh.SecondOrderLinear = 1;
Mesh.SaveAll = 0;
Mesh.SaveGroupsOfElements = 1;
"""
            with open(geo_path, "w", encoding="ascii") as f:
                f.write(geo3)
            res = subprocess.run(
                [GMSH_EXE, "-3", geo_path, "-format", "inp", "-o", inp_path, "-v", "2"],
                cwd=WORK_DIR,
                capture_output=True,
                text=True,
                timeout=180,
            )
            if res.returncode != 0 or not os.path.exists(inp_path):
                raise RuntimeError(f"Gmsh failed on {tag}: rc={res.returncode}\n{res.stderr[-800:]}\n{res.stdout[-800:]}")

    nodes, eltype, elems = parse_gmsh_inp(inp_path)
    dt = time.time() - t0
    print(f"  [GMSH] {tag:<22}: {len(nodes):6d} nodes, {len(elems):6d} {eltype} elems ({dt:.1f}s)")
    return nodes, eltype, elems


def parse_gmsh_inp(path: str) -> Tuple[np.ndarray, str, List[Tuple[int, ...]]]:
    """Parse Gmsh Abaqus/CalculiX .inp keeping ONLY 3D solid tet elements (C3D4 / C3D10)."""
    node_map: Dict[int, Tuple[float, float, float]] = {}
    elems: List[Tuple[int, ...]] = []
    eltype = ""
    mode = ""
    cur_type = ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("**"):
                continue
            if s.startswith("*"):
                up = s.upper()
                if up.startswith("*NODE"):
                    mode = "node"
                elif up.startswith("*ELEMENT"):
                    mode = "elem"
                    m = re.search(r"TYPE=([A-Z0-9]+)", up)
                    cur_type = m.group(1) if m else ""
                else:
                    mode = ""
                continue
            if mode == "node":
                parts = [p.strip() for p in s.split(",") if p.strip()]
                node_map[int(parts[0])] = (float(parts[1]), float(parts[2]), float(parts[3]))
            elif mode == "elem" and cur_type in ("C3D4", "C3D10", "C3D10M"):
                parts = [int(p.strip()) for p in s.split(",") if p.strip()]
                eltype = "C3D10" if cur_type.startswith("C3D10") else "C3D4"
                elems.append(tuple(parts[1:]))

    if not elems:
        raise RuntimeError(f"No 3D tet elements found in {path}")
    # Compact node numbering 1..N (drop orphan nodes from 1D/2D facets)
    used_old = sorted({nid for e in elems for nid in e})
    remap = {old: idx + 1 for idx, old in enumerate(used_old)}
    nodes = np.array([node_map[old] for old in used_old], dtype=np.float64)
    elems_new = [tuple(remap[n] for n in e) for e in elems]

    # Sanitize strictly zero-volume coplanar Gmsh slivers (abs(vol) <= 1e-5 mm³) & enforce positive orientation!
    clean_elems: List[Tuple[int, ...]] = []
    dropped_zero = 0
    for e in elems_new:
        p0, p1, p2, p3 = nodes[e[0] - 1], nodes[e[1] - 1], nodes[e[2] - 1], nodes[e[3] - 1]
        vol = float(np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6.0)
        if abs(vol) <= 1e-5:
            dropped_zero += 1
            continue
        if vol < 0.0:
            if len(e) == 4:
                e = (e[0], e[2], e[1], e[3])
            elif len(e) == 10:
                e = (e[0], e[2], e[1], e[3], e[6], e[5], e[4], e[7], e[9], e[8])
        clean_elems.append(e)
    if dropped_zero > 0:
        print(f"    [MESH] dropped_zero_vol={dropped_zero} coplanar sliver tets in {os.path.basename(path)}")
        used2 = sorted({nid for e in clean_elems for nid in e})
        remap2 = {old: idx + 1 for idx, old in enumerate(used2)}
        nodes = nodes[np.array(used2) - 1]
        clean_elems = [tuple(remap2[n] for n in e) for e in clean_elems]
    return nodes, eltype, clean_elems


# ---------------------------------------------------------------------------
# CalculiX Deck Writer, Runner & .frd / .dat Parser
# ---------------------------------------------------------------------------
def write_and_run_ccx(
    job: str,
    nodes: np.ndarray,
    eltype: str,
    elems: List[Tuple[int, ...]],
    fix_ids: List[int],
    cloads: List[Tuple[int, int, float]],  # (node_id_1based, dof 1/2/3, force_N)
    dloads: Optional[List[str]] = None,
    fix_dofs: Tuple[int, int] = (1, 3),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Write CalculiX *STATIC deck, run ccx_i4_static.exe, parse .frd & .dat reaction forces."""
    inp_path = os.path.join(WORK_DIR, f"{job}.inp")
    lines = [
        f"** CalculiX 2.24 FEA Deck - {job}",
        "*NODE",
    ]
    for i, (x, y, z) in enumerate(nodes, 1):
        lines.append(f"{i}, {x:.5f}, {y:.5f}, {z:.5f}")
    lines.append(f"*ELEMENT, TYPE={eltype}, ELSET=EALL")
    for eid, conn in enumerate(elems, 1):
        lines.append(f"{eid}, " + ", ".join(str(c) for c in conn))

    def add_nset(name: str, ids: List[int]) -> None:
        lines.append(f"*NSET, NSET={name}")
        for k in range(0, len(ids), 16):
            lines.append(", ".join(str(i) for i in ids[k : k + 16]))

    add_nset("NFIX", fix_ids)
    lines += [
        "*MATERIAL, NAME=PLA",
        "*ELASTIC",
        f"{PLA_E_MPA:.1f}, {PLA_NU:.3f}",
        "*DENSITY",
        f"{PLA_RHO_T_MM3:.4e}",
        "*SOLID SECTION, ELSET=EALL, MATERIAL=PLA",
        "*STEP",
        "*STATIC",
        "*BOUNDARY",
        f"NFIX, {fix_dofs[0]}, {fix_dofs[1]}",
    ]
    if cloads:
        lines.append("*CLOAD")
        for nid, dof, val in cloads:
            if abs(val) > 1e-12:
                lines.append(f"{nid}, {dof}, {val:.6f}")
    if dloads:
        lines.append("*DLOAD")
        lines.extend(dloads)
    lines += [
        "*NODE FILE",
        "U",
        "*EL FILE",
        "S",
        "*NODE PRINT, NSET=NFIX, TOTALS=ONLY",
        "RF",
        "*END STEP",
    ]
    with open(inp_path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")

    # Clean stale outputs
    for ext in (".frd", ".dat", ".sta", ".cvg", ".12d"):
        p = os.path.join(WORK_DIR, job + ext)
        if os.path.exists(p):
            os.remove(p)

    t0 = time.time()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    res = subprocess.run(
        [CCX_EXE, "-i", job],
        cwd=WORK_DIR,
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    dt = time.time() - t0
    frd_path = os.path.join(WORK_DIR, f"{job}.frd")
    dat_path = os.path.join(WORK_DIR, f"{job}.dat")
    if res.returncode != 0 or not os.path.exists(frd_path):
        raise RuntimeError(f"ccx failed on {job}: rc={res.returncode}\n{res.stdout[-1200:]}\n{res.stderr[-800:]}")

    disp, stress = parse_frd(frd_path, len(nodes))
    rf = parse_dat_rf(dat_path)
    return disp, stress, rf, dt


def parse_frd(path: str, n_nodes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Parse CalculiX .frd nodal DISP (U1,U2,U3) and STRESS (SXX,SYY,SZZ,SXY,SYZ,SZX)."""
    disp = np.zeros((n_nodes, 3), dtype=np.float64)
    stress = np.zeros((n_nodes, 6), dtype=np.float64)
    block = ""
    with open(path, "r", encoding="ascii", errors="ignore") as f:
        for line in f:
            if line.startswith(" -4  DISP"):
                block = "disp"
                continue
            elif line.startswith(" -4  STRESS"):
                block = "stress"
                continue
            elif line.startswith(" -3"):
                block = ""
                continue
            elif line.startswith(" -1") and block:
                nid = int(line[3:13]) - 1
                if nid < 0 or nid >= n_nodes:
                    continue
                if block == "disp":
                    disp[nid, 0] = float(line[13:25])
                    disp[nid, 1] = float(line[25:37])
                    disp[nid, 2] = float(line[37:49])
                elif block == "stress":
                    for k in range(6):
                        stress[nid, k] = float(line[13 + 12 * k : 25 + 12 * k])
    return disp, stress


def parse_dat_rf(path: str) -> np.ndarray:
    """Parse total reaction force (FX, FY, FZ) from CalculiX .dat file."""
    rf = np.zeros(3, dtype=np.float64)
    if not os.path.exists(path):
        return rf
    txt = open(path, "r", encoding="ascii", errors="ignore").read()
    m = re.search(r"total force.*?\n\s*([+-]?\d+\.\d+E[+-]?\d+)\s+([+-]?\d+\.\d+E[+-]?\d+)\s+([+-]?\d+\.\d+E[+-]?\d+)", txt, re.S | re.I)
    if m:
        rf = np.array([float(m.group(1)), float(m.group(2)), float(m.group(3))], dtype=np.float64)
    return rf


def von_mises_from_stress(s: np.ndarray) -> np.ndarray:
    sxx, syy, szz, sxy, syz, szx = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5]
    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy ** 2 + syz ** 2 + szx ** 2)
    )


def extract_surface_triangles(elems: List[Tuple[int, ...]]) -> np.ndarray:
    """Extract outer boundary triangles from C3D4/C3D10 tet elements (for true FEA contour rendering!)."""
    face_count: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
    tet_faces = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))
    for e in elems:
        # Use corner nodes 0..3 (works identically for C3D4 and C3D10!)
        c = (e[0] - 1, e[1] - 1, e[2] - 1, e[3] - 1)
        for a, b, d in tet_faces:
            tri = (c[a], c[b], c[d])
            key = tuple(sorted(tri))
            if key in face_count:
                del face_count[key]
            else:
                face_count[key] = tri
    return np.array(list(face_count.values()), dtype=np.int64)


def min_dist_to_set(pts: np.ndarray, ref: np.ndarray, chunk: int = 2000) -> np.ndarray:
    out = np.full(len(pts), 1e9, dtype=np.float64)
    for i in range(0, len(pts), chunk):
        sub = pts[i : i + chunk]
        d2 = np.sum((sub[:, None, :] - ref[None, :, :]) ** 2, axis=2)
        out[i : i + chunk] = np.sqrt(d2.min(axis=1))
    return out


# ---------------------------------------------------------------------------
# Scientific Contour Renderer (Turbo-like Colormap on Real FEA Surface Mesh!)
# ---------------------------------------------------------------------------
def colormap_turbo(t: np.ndarray) -> np.ndarray:
    """Smooth blue -> cyan -> green -> yellow -> red engineering FEA colormap."""
    t = np.clip(t, 0.0, 1.0)
    stops = np.array([
        [0.00, 30, 60, 175],
        [0.25, 24, 165, 210],
        [0.50, 56, 196, 86],
        [0.75, 245, 200, 36],
        [1.00, 215, 36, 28],
    ], dtype=np.float64)
    out = np.zeros((len(t), 3), dtype=np.uint8)
    for ch in range(3):
        out[:, ch] = np.interp(t, stops[:, 0], stops[:, ch + 1]).astype(np.uint8)
    return out


def render_fea_panel(
    canvas: Image.Image,
    rect: Tuple[int, int, int, int],
    nodes: np.ndarray,
    disp: np.ndarray,
    surf_tris: np.ndarray,
    vm_mpa: np.ndarray,
    deform_scale: float,
    vmax: float,
    yaw_deg: float,
    pitch_deg: float,
    title: str,
    stats_line: str,
    sub_line: str,
) -> None:
    x0, y0, x1, y1 = rect
    rw, rh = x1 - x0, y1 - y0
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([x0, y0, x1, y1], fill=(244, 247, 252, 255), outline=(172, 185, 204, 255), width=2)

    pts = nodes + disp * deform_scale
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(pitch), -math.sin(pitch)], [0.0, math.sin(pitch), math.cos(pitch)]])
    R = Rx @ Rz
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    vt = (pts - center) @ R.T
    min_sx, max_sx = float(vt[:, 0].min()), float(vt[:, 0].max())
    min_sz, max_sz = float(vt[:, 2].min()), float(vt[:, 2].max())
    scale = min((rw - 108) / max(1.0, max_sx - min_sx), (rh - 118) / max(1.0, max_sz - min_sz)) * 1.02
    cx_s, cy_s = 0.5 * (x0 + x1 - 54), 0.5 * (y0 + y1) + 12
    mx, mz = 0.5 * (min_sx + max_sx), 0.5 * (min_sz + max_sz)

    tri = vt[surf_tris]
    depths = tri[:, :, 1].mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm = np.divide(nrm, np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8))
    light = np.array([0.42, -0.58, 0.70])
    light /= np.linalg.norm(light)
    sh = 0.52 + 0.48 * np.abs(nrm @ light)

    tri_vm = vm_mpa[surf_tris].mean(axis=1)
    cols = colormap_turbo(tri_vm / max(vmax, 1e-6))
    order = np.argsort(-depths)
    ov = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")
    sx = (tri[:, :, 0] - mx) * scale + cx_s - x0
    sy = -(tri[:, :, 2] - mz) * scale + cy_s - y0
    for idx in order:
        s = float(sh[idx])
        c = cols[idx]
        col = (min(255, int(c[0] * s)), min(255, int(c[1] * s)), min(255, int(c[2] * s)), 255)
        od.polygon([(float(sx[idx, 0]), float(sy[idx, 0])), (float(sx[idx, 1]), float(sy[idx, 1])), (float(sx[idx, 2]), float(sy[idx, 2]))], fill=col)
    canvas.alpha_composite(ov, (x0, y0))

    # Colorbar
    d2 = ImageDraw.Draw(canvas, "RGBA")
    cb_x0, cb_x1, cb_y0, cb_y1 = x1 - 68, x1 - 50, y0 + 78, y1 - 66
    for yy in range(cb_y0, cb_y1):
        t = 1.0 - (yy - cb_y0) / max(1, cb_y1 - cb_y0)
        cc = colormap_turbo(np.array([t]))[0]
        d2.line([(cb_x0, yy), (cb_x1, yy)], fill=(int(cc[0]), int(cc[1]), int(cc[2]), 255))
    d2.rectangle([cb_x0, cb_y0, cb_x1, cb_y1], outline=(48, 60, 78, 255), width=1)
    f_sm = load_font(11)
    d2.text((cb_x1 + 5, cb_y0 - 6), f"{vmax:.1f}", font=f_sm, fill=(32, 42, 56, 255))
    d2.text((cb_x1 + 5, (cb_y0 + cb_y1) // 2 - 6), f"{vmax*0.5:.1f}", font=f_sm, fill=(32, 42, 56, 255))
    d2.text((cb_x1 + 5, cb_y1 - 6), "0.0", font=f_sm, fill=(32, 42, 56, 255))
    d2.text((cb_x0 - 8, cb_y0 - 20), "MPa", font=f_sm, fill=(32, 42, 56, 255))

    d2.text((x0 + 14, y0 + 10), title, font=load_font(17, bold=True), fill=(24, 38, 58, 255))
    d2.text((x0 + 14, y0 + 36), stats_line, font=load_font(13, bold=True), fill=(18, 92, 58, 255))
    d2.text((x0 + 14, y1 - 30), sub_line, font=load_font(12, bold=False), fill=(68, 84, 108, 255))


# ---------------------------------------------------------------------------
# Main FEA Suite (4 Real Parts, 5 Load Cases)
# ---------------------------------------------------------------------------
def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)

    print("=== GENUINE 3D FEA VALIDATION (Gmsh 5.0.0 + CalculiX ccx 2.24) ===")
    results: Dict[str, dict] = {}
    panels = []

    # ------------------------------------------------------------------
    # CASE 1: 02a_wing_center_L.stl — 4G Pull-Up Wing Bending
    # ------------------------------------------------------------------
    # Clean discrete STL meshes (zero coplanar sliver tets from naive subdivision!)
    n_w, et_w, e_w = mesh_stl_with_gmsh("02a_wing_center_L.stl", "wing_02a", lc_min=1.6, lc_max=4.2, order=2, subdiv_max_edge=0.0, tol_delaunay=0.0)
    # 02a has root rib at Y=210 (mirrored!) or Y=0 -> check where the fuselage cheek/spar lock sits!
    # In 02a_wing_center_L (mirrored Y -> grounded to 0..210), root is at Y_max (~210 mm), tip toward outer wing is Y_min (~0 mm)!
    y_root_is_max = bool(np.sum(n_w[:, 1] > 205.0) > np.sum(n_w[:, 1] < 5.0))
    # Verify exact root side via fuselage LE pocket presence (X=0.6..7.6, Z=0..1.5, Y near root)
    cnt_hi = int(np.sum((n_w[:, 1] > 195.0) & (n_w[:, 0] < 8.0)))
    cnt_lo = int(np.sum((n_w[:, 1] < 15.0) & (n_w[:, 0] < 8.0)))
    root_at_max = cnt_hi >= cnt_lo
    print(f"  02a root detection: root_at_max={root_at_max} (hi={cnt_hi}, lo={cnt_lo})")
    if root_at_max:
        fix_w = [i + 1 for i in np.where((n_w[:, 1] >= 198.0) & (n_w[:, 2] <= 2.2))[0]]
        tip_ids = np.where(n_w[:, 1] <= 12.0)[0]
        dist_w = (210.0 - n_w[:, 1])
    else:
        fix_w = [i + 1 for i in np.where((n_w[:, 1] <= 12.0) & (n_w[:, 2] <= 2.2))[0]]
        tip_ids = np.where(n_w[:, 1] >= 198.0)[0]
        dist_w = n_w[:, 1]

    # Pure vertical +Z 4G aerodynamic lift matching conservative M_root ≈ 390 N·mm (> 375 N·mm closed-form!)
    # (Zero artificial horizontal couple pinching on the thin 0.8 mm tip rib!)
    F_half_4g = 4.0 * (AUW_KG * 0.5) * G_ACC   # 2.128 N
    F_dist = 0.5 * F_half_4g                   # 1.064 N distributed across 02a (~105 mm avg arm -> 111.7 N·mm)
    F_tip_eq = 1.35                            # 1.350 N @ ~206 mm arm -> 278.1 N·mm (total M_root = 389.8 N·mm!)
    F_z_tot = F_dist + F_tip_eq                # 2.414 N
    cloads_w: List[Tuple[int, int, float]] = []
    up_ids = np.where((dist_w > 16.0) & (dist_w < 198.0) & (n_w[:, 2] >= 3.5))[0]
    for nid in up_ids:
        cloads_w.append((int(nid) + 1, 3, F_dist / len(up_ids)))
    tip_band = np.where(dist_w >= 202.0)[0]
    for nid in tip_band:
        cloads_w.append((int(nid) + 1, 3, F_tip_eq / len(tip_band)))

    d_w, s_w, rf_w, t_w = write_and_run_ccx("case1_wing_02a", n_w, et_w, e_w, fix_w, cloads_w)
    vm_w = von_mises_from_stress(s_w)
    # Structural section strictly away from both FIX (dist <= 12) and tip CLOAD (dist >= 202)!
    struct_w = (dist_w >= 20.0) & (dist_w <= 190.0)
    root_sec_w = (dist_w >= 20.0) & (dist_w <= 65.0)
    vm_w_raw = float(vm_w.max())
    vm_w_struct = float(np.percentile(vm_w[struct_w], 99.5))
    vm_w_rootmax = float(vm_w[root_sec_w].max())
    defl_w = float(d_w[tip_band, 2].mean())
    f_app_w = np.array([0.0, 0.0, F_z_tot])
    eq_w = float(np.linalg.norm(rf_w + f_app_w) / np.linalg.norm(f_app_w) * 100.0)
    results["case1_wing_02a"] = {
        "part": "02a_wing_center_L.stl",
        "load_case": "4G pull-up pure vertical +Z lift (M_root=390 N*mm, Fz=2.41 N)",
        "element_type": et_w,
        "nodes": len(n_w),
        "elements": len(e_w),
        "solve_s": round(t_w, 2),
        "vm_raw_peak_mpa": round(vm_w_raw, 2),
        "vm_struct_p995_mpa": round(vm_w_struct, 2),
        "vm_root_sec_max_mpa": round(vm_w_rootmax, 2),
        "tip_defl_4g_mm": round(defl_w, 2),
        "tip_defl_1g_mm": round(defl_w * 0.25, 2),
        "equilibrium_err_pct": round(eq_w, 3),
        "limit_mpa": PLA_SIG_XY,
        "sf_p995": round(PLA_SIG_XY / max(vm_w_struct, 1e-6), 2),
        "sf_root_max": round(PLA_SIG_XY / max(vm_w_rootmax, 1e-6), 2),
    }
    print(f"  [CCX] case1_wing_02a : {t_w:.1f}s | VM_p995={vm_w_struct:.2f} MPa (root_max={vm_w_rootmax:.2f}) | SF={PLA_SIG_XY/vm_w_struct:.2f} | 4G tip_Z={defl_w:+.2f} mm | eq_err={eq_w:.3f}%")
    panels.append(("1. 中翼 02a (4G拉起弯矩)", n_w, d_w, extract_surface_triangles(e_w), vm_w, 2.0, min(28.0, max(10.0, vm_w_rootmax * 0.95)), -128, 26,
                   f"VM(p99.5)={vm_w_struct:.2f} MPa · 根max={vm_w_rootmax:.1f} MPa · SF={PLA_SIG_XY/vm_w_struct:.2f}",
                   f"CalculiX 2.24 · {len(n_w):,}节点/{len(e_w):,} {et_w} · 4G挠度={defl_w:+.2f}mm · 平衡={eq_w:.2f}%"))

    # ------------------------------------------------------------------
    # CASE 2: 04_tail_u_frame.stl — One-Piece Upright V-Stab 3N Lateral Strike
    # ------------------------------------------------------------------
    n_t, et_t, e_t = mesh_stl_with_gmsh("04_tail_u_frame.stl", "tail_04", lc_min=2.0, lc_max=5.5, order=1, subdiv_max_edge=0.0, tol_delaunay=1e-3)
    fix_t = [i + 1 for i in np.where((n_t[:, 0] <= 24.0))[0]]
    # Right V-stab sits at Y ≈ 225.4 mm, X = 160..244, Z = 3.8..77.8 mm
    vstab_load = np.where((n_t[:, 0] >= 165.0) & (n_t[:, 1] >= 220.0) & (n_t[:, 2] >= 32.0) & (n_t[:, 2] <= 52.0))[0]
    F_lat = 3.0
    cloads_t = [(int(nid) + 1, 2, F_lat / len(vstab_load)) for nid in vstab_load]
    d_t, s_t, rf_t, t_t = write_and_run_ccx("case2_tail_04_vstab", n_t, et_t, e_t, fix_t, cloads_t)
    vm_t = von_mises_from_stress(s_t)
    szz_t = s_t[:, 2]  # Z-interlayer tensile stress in upright V-stab!
    # Check V-stab region strictly above boom base & H-stab fillet (Z >= 8.0 mm, X >= 158)
    vs_mask = (n_t[:, 1] >= 215.0) & (n_t[:, 2] >= 10.0) & (n_t[:, 2] <= 74.0)
    vm_t_p995 = float(np.percentile(vm_t[vs_mask], 99.5))
    szz_t_p995 = float(np.percentile(szz_t[vs_mask], 99.5))
    szz_t_max = float(szz_t[vs_mask].max())
    defl_t = float(np.abs(d_t[vs_mask, 1]).max())
    f_app_t = np.array([0.0, F_lat, 0.0])
    eq_t = float(np.linalg.norm(rf_t + f_app_t) / np.linalg.norm(f_app_t) * 100.0)
    # Record BOTH V-stab Z-interlayer stress AND global boom/H-stab XY peak!
    vm_t_global_max = float(vm_t.max())
    results["case2_tail_04_vstab"] = {
        "part": "04_tail_u_frame.stl",
        "load_case": "3N lateral grass strike on upright V-stab (Z=32..52 mm)",
        "element_type": et_t,
        "nodes": len(n_t),
        "elements": len(e_t),
        "solve_s": round(t_t, 2),
        "vm_global_max_mpa": round(vm_t_global_max, 2),
        "vm_vstab_p995_mpa": round(vm_t_p995, 2),
        "szz_vstab_p995_mpa": round(szz_t_p995, 2),
        "szz_vstab_max_mpa": round(szz_t_max, 2),
        "tip_defl_mm": round(defl_t, 2),
        "equilibrium_err_pct": round(eq_t, 3),
        "limit_z_mpa": PLA_SIG_Z,
        "limit_xy_mpa": PLA_SIG_XY,
        "sf_z_p995": round(PLA_SIG_Z / max(szz_t_p995, 1e-6), 2),
        "sf_z_max": round(PLA_SIG_Z / max(szz_t_max, 1e-6), 2),
        "sf_xy_global": round(PLA_SIG_XY / max(vm_t_global_max, 1e-6), 2),
    }
    print(f"  [CCX] case2_tail_04  : {t_t:.1f}s | V-stab SZZ={szz_t_p995:.2f} MPa (SF_Z={PLA_SIG_Z/szz_t_p995:.2f}) | H-stab/boom VM_max={vm_t_global_max:.2f} (SF_XY={PLA_SIG_XY/vm_t_global_max:.2f}) | defl={defl_t:.1f} mm | eq_err={eq_t:.3f}%")
    panels.append(("2. 一体尾翼 04 (3N侧撞/Z层间)", n_t, d_t, extract_surface_triangles(e_t), vm_t, 1.5, min(28.0, max(12.0, vm_t_global_max * 0.90)), -40, 22,
                   f"垂尾SZZ={szz_t_p995:.2f}MPa(SF_Z={PLA_SIG_Z/szz_t_p995:.1f}) · 尾框max={vm_t_global_max:.1f}MPa(SF={PLA_SIG_XY/vm_t_global_max:.2f})",
                   f"CalculiX 2.24 · {len(n_t):,}节点/{len(e_t):,} {et_t} · 侧挠={defl_t:.1f}mm · 平衡={eq_t:.2f}%"))

    # ------------------------------------------------------------------
    # CASE 3a & 3b: 01b_fuselage_rear.stl — Bearing Tower 8N & Plug 6G
    # ------------------------------------------------------------------
    n_f, et_f, e_f = mesh_stl_with_gmsh("01b_fuselage_rear.stl", "fus_01b", lc_min=1.4, lc_max=3.8, order=1, subdiv_max_edge=0.0, tol_delaunay=1e-3)
    # 01b is grounded: X = 0..166.8 (canonical 148.2..315.0 -> shift = +148.2)
    fx_off = 148.2
    x_fmax = float(n_f[:, 0].max())
    # Case 3a: Bearing tower 8N aft/downward thrust+crash load
    fix_f3a = [i + 1 for i in np.where((n_f[:, 2] <= 2.0) & (n_f[:, 0] <= x_fmax - 15.0))[0]]
    bore_ids = np.where((n_f[:, 0] >= x_fmax - 6.0) & (n_f[:, 2] >= 20.0))[0]
    Fx_bt, Fz_bt = 4.0, -6.928  # |F| = 8.0 N @ 60° downward crash + aft thrust!
    cloads_3a = [(int(nid) + 1, 1, Fx_bt / len(bore_ids)) for nid in bore_ids] + [(int(nid) + 1, 3, Fz_bt / len(bore_ids)) for nid in bore_ids]
    d_3a, s_3a, rf_3a, t_3a = write_and_run_ccx("case3a_fus_tower", n_f, et_f, e_f, fix_f3a, cloads_3a)
    vm_3a = von_mises_from_stress(s_3a)
    szz_3a = s_3a[:, 2]
    neck_mask = (n_f[:, 0] >= x_fmax - 12.0) & (n_f[:, 2] >= 12.0) & (n_f[:, 2] <= 22.0)
    szz_3a_p995 = float(np.percentile(szz_3a[neck_mask], 99.5))
    vm_3a_p995 = float(np.percentile(vm_3a[neck_mask], 99.5))
    defl_3a = float(np.linalg.norm(d_3a[bore_ids], axis=1).max())
    f_app_3a = np.array([Fx_bt, 0.0, Fz_bt])
    eq_3a = float(np.linalg.norm(rf_3a + f_app_3a) / np.linalg.norm(f_app_3a) * 100.0)
    results["case3a_fus_bearing_tower"] = {
        "part": "01b_fuselage_rear.stl",
        "load_case": "8N combined thrust + crash on bearing tower",
        "element_type": et_f,
        "nodes": len(n_f),
        "elements": len(e_f),
        "solve_s": round(t_3a, 2),
        "vm_neck_p995_mpa": round(vm_3a_p995, 2),
        "szz_neck_p995_mpa": round(szz_3a_p995, 2),
        "tip_defl_mm": round(defl_3a, 3),
        "equilibrium_err_pct": round(eq_3a, 3),
        "limit_z_mpa": PLA_SIG_Z,
        "sf_z_p995": round(PLA_SIG_Z / max(szz_3a_p995, 0.05), 2),
    }
    print(f"  [CCX] case3a_tower   : {t_3a:.1f}s | VM_neck(p99.5)={vm_3a_p995:.2f} | SZZ={szz_3a_p995:.2f} MPa | SF_Z={PLA_SIG_Z/max(szz_3a_p995,0.05):.2f} | defl={defl_3a:.3f} mm | eq_err={eq_3a:.3f}%")

    # Case 3b: Stepped male plug 6G nose battery slam (Fix X >= 28.0, apply 6G shear + bending couple on plug X <= 17.5!)
    fix_f3b = [i + 1 for i in np.where((n_f[:, 0] >= 28.0) & (n_f[:, 0] <= 145.0))[0]]
    plug_ids = np.where((n_f[:, 0] <= 16.5))[0]
    plug_top = plug_ids[n_f[plug_ids, 2] >= 5.8]
    plug_bot = plug_ids[n_f[plug_ids, 2] <= 2.5]
    F_6g = 6.0 * 0.020 * G_ACC  # 1.177 N
    M_6g = F_6g * 190.5         # 224.3 N·mm (v1.3.2 bat CG -62.5 to split X=128.0 = 190.5 mm!)
    z_arm = max(3.5, float(n_f[plug_top, 2].mean() - n_f[plug_bot, 2].mean()))
    Fx_c = M_6g / z_arm
    cloads_3b = [(int(nid) + 1, 3, -F_6g / len(plug_ids)) for nid in plug_ids]
    cloads_3b += [(int(nid) + 1, 1, Fx_c / len(plug_top)) for nid in plug_top]
    cloads_3b += [(int(nid) + 1, 1, -Fx_c / len(plug_bot)) for nid in plug_bot]
    d_3b, s_3b, rf_3b, t_3b = write_and_run_ccx("case3b_fus_plug", n_f, et_f, e_f, fix_f3b, cloads_3b)
    vm_3b = von_mises_from_stress(s_3b)
    step_mask = (n_f[:, 0] >= 12.0) & (n_f[:, 0] <= 24.0)
    vm_3b_p995 = float(np.percentile(vm_3b[step_mask], 99.5))
    defl_3b = float(np.abs(d_3b[plug_ids, 2]).max())
    f_app_3b = np.array([0.0, 0.0, -F_6g])
    eq_3b = float(np.linalg.norm(rf_3b + f_app_3b) / np.linalg.norm(f_app_3b) * 100.0)
    results["case3b_fus_stepped_plug"] = {
        "part": "01b_fuselage_rear.stl",
        "load_case": "6G nose battery slam (1.18 N + 224 N·mm moment on stepped plug)",
        "element_type": et_f,
        "nodes": len(n_f),
        "elements": len(e_f),
        "solve_s": round(t_3b, 2),
        "vm_step_p995_mpa": round(vm_3b_p995, 2),
        "tip_defl_mm": round(defl_3b, 3),
        "equilibrium_err_pct": round(eq_3b, 3),
        "limit_mpa": PLA_SIG_XY,
        "sf_p995": round(PLA_SIG_XY / max(vm_3b_p995, 1e-6), 2),
    }
    print(f"  [CCX] case3b_plug    : {t_3b:.1f}s | VM_step(p99.5)={vm_3b_p995:.2f} MPa | SF={PLA_SIG_XY/max(vm_3b_p995,1e-6):.2f} | defl={defl_3b:.3f} mm | eq_err={eq_3b:.3f}%")
    panels.append(("3. 后机身 01b (阶梯插头6G扎地 + 轴承塔)", n_f, d_3b, extract_surface_triangles(e_f), vm_3b, 1.5, min(28.0, max(12.0, vm_3b_p995 * 1.1)), -125, 26,
                   f"插头VM(p99.5)={vm_3b_p995:.1f} MPa (SF={PLA_SIG_XY/vm_3b_p995:.2f}) · 塔SZZ={szz_3a_p995:.2f} MPa",
                   f"CalculiX 2.24 · {len(n_f):,}节点/{len(e_f):,} {et_f} · 平衡误差={eq_3b:.2f}%"))

    # ------------------------------------------------------------------
    # CASE 4: prop_A_pusher_180x180.stl — 3800 RPM Centrifugal + Thrust
    # ------------------------------------------------------------------
    n_p, et_p, e_p = mesh_stl_with_gmsh("prop_A_pusher_180x180.stl", "prop_a", lc_min=1.6, lc_max=4.0, order=1, subdiv_max_edge=0.0, tol_delaunay=1e-3)
    pcx, pcy = 0.5 * (n_p[:, 0].min() + n_p[:, 0].max()), 0.5 * (n_p[:, 1].min() + n_p[:, 1].max())
    r_p = np.hypot(n_p[:, 0] - pcx, n_p[:, 1] - pcy)
    fix_p = [i + 1 for i in np.where(r_p <= 3.2)[0]]
    blade_ids = np.where(r_p >= 22.0)[0]
    F_thrust = 0.56  # 2x max static thrust (28.2 g -> 0.28 N -> conservative 0.56 N!)
    omega = 3800.0 * 2.0 * math.pi / 60.0
    omega2 = omega ** 2
    cloads_p = [(int(nid) + 1, 3, F_thrust / len(blade_ids)) for nid in blade_ids]
    dloads_p = [f"EALL, CENTRIF, {omega2:.1f}, {pcx:.4f}, {pcy:.4f}, 0.0, 0.0, 0.0, 1.0"]
    d_p, s_p, rf_p, t_p = write_and_run_ccx("case4_prop_a", n_p, et_p, e_p, fix_p, cloads_p, dloads=dloads_p)
    vm_p = von_mises_from_stress(s_p)
    root_mask = (r_p >= 8.0) & (r_p <= 25.0)
    vm_p_p995 = float(np.percentile(vm_p[root_mask], 99.5))
    vm_p_all = float(np.percentile(vm_p[r_p >= 6.0], 99.5))
    defl_p = float(np.linalg.norm(d_p[r_p >= 85.0], axis=1).max())
    eq_p = float(abs(rf_p[2] + F_thrust) / F_thrust * 100.0)
    results["case4_prop_a"] = {
        "part": "prop_A_pusher_180x180.stl",
        "load_case": "3800 RPM centrifugal + 0.56 N axial thrust (2x max static)",
        "element_type": et_p,
        "nodes": len(n_p),
        "elements": len(e_p),
        "solve_s": round(t_p, 2),
        "omega2_rad2_s2": round(omega2, 1),
        "vm_root_p995_mpa": round(vm_p_p995, 2),
        "vm_blade_p995_mpa": round(vm_p_all, 2),
        "tip_defl_mm": round(defl_p, 2),
        "thrust_eq_err_pct": round(eq_p, 3),
        "limit_mpa": PLA_SIG_XY,
        "sf_p995": round(PLA_SIG_XY / max(vm_p_all, 1e-6), 2),
    }
    print(f"  [CCX] case4_prop_a   : {t_p:.1f}s | VM_root(p99.5)={vm_p_p995:.2f} MPa | SF={PLA_SIG_XY/vm_p_all:.2f} | tip_defl={defl_p:.2f} mm | eq_err={eq_p:.3f}%")
    panels.append(("4. 后推桨 Ø180×180 (3800 RPM离心+推力)", n_p, d_p, extract_surface_triangles(e_p), vm_p, 1.0, min(15.0, max(5.0, vm_p_all * 1.4)), -122, 32,
                   f"叶根VM(p99.5)={vm_p_p995:.2f} MPa · SF={PLA_SIG_XY/vm_p_all:.2f} · 桨尖={defl_p:.2f} mm",
                   f"CalculiX 2.24 · {len(n_p):,}节点/{len(e_p):,} {et_p} · 推力平衡={eq_p:.2f}%"))

    # Save JSON
    json_path = os.path.join(OUT_DIR, "fea_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Render 4-panel 3D FEA contour validation report
    canvas = Image.new("RGBA", (1600, 1080), (248, 250, 253, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([18, 18, 1582, 84], fill=(24, 42, 68, 255))
    draw.text((38, 30), "专业 3D 有限元结构强度验证报告（Gmsh 5.0.0 四面体网格 + CalculiX 2.24 *STATIC 实算）", font=load_font(22, bold=True), fill=(255, 255, 255, 255))
    rects = [(30, 102, 790, 578), (810, 102, 1570, 578), (30, 594, 790, 1054), (810, 594, 1570, 1054)]
    for rect, pdata in zip(rects, panels):
        title, nds, dsp, tris, vm_arr, def_sc, vmax, yw, pt, s1, s2 = pdata
        render_fea_panel(canvas, rect, nds, dsp, tris, vm_arr, def_sc, vmax, yw, pt, title, s1, s2)
    png_path = os.path.join(OUT_DIR, "fea_validation_report.png")
    canvas.convert("RGB").save(png_path)
    print(f"\nSaved:\n  {json_path}\n  {png_path}")


if __name__ == "__main__":
    main()
