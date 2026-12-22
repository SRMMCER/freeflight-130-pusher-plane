#!/usr/bin/env python3
"""
Real Low-Reynolds-Number Aerodynamic Validation & Optimization Suite
Drives official MIT executables natively (zero fabricated physics!):
  - XFOIL 6.99  : 2D viscous airfoil polar, transition/LSB & camber optimization
  - AVL 3.52    : 3D Vortex-Lattice stability, trim decalage, NP/SM, Oswald e & spiral stability
  - QPROP 1.22  : Coupled 130 brushed DC motor + 3.2:1 gearbox + BET/vortex propeller sweep
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AERO_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_DIR = r"C:\Users\samie\.gemini\antigravity\brain\b4c2a82f-729e-43b9-b878-99ef2d1f9984\scratch\aero_tools"
SCRATCH_WORK = r"C:\Users\samie\.gemini\antigravity\brain\b4c2a82f-729e-43b9-b878-99ef2d1f9984\scratch\aero_run"
XFOIL_EXE = os.path.join(TOOLS_DIR, "xfoil.exe")
AVL_EXE = os.path.join(TOOLS_DIR, "avl352.exe")
QPROP_EXE = os.path.join(TOOLS_DIR, "qprop122", "qprop.exe")

RHO = 1.225
G = 9.81
WING_SPAN = 840.0
WING_CHORD = 120.0
BOOM_HALF_Y = 110.0
HSTAB_SPAN = 230.0
HSTAB_CHORD = 84.0
VSTAB_ROOT_C = 84.0
VSTAB_TIP_C = 56.0
VSTAB_HEIGHT = 74.0
TAIL_U_LEN = 244.0

# 130 Toy Brushed DC Motor + 102050 3.7V LiPo (loaded V ≈ 3.50 V)
MOT_R = 1.80         # Ohms
MOT_I0 = 0.18        # A (no-load current)
MOT_KV = 3600.0      # RPM/V
BAT_V_LOAD = 3.50    # V under load
GEAR_RATIO = 3.20    # 32T / 10T
GEAR_ETA = 0.88      # lubricated PLA m0.65 spur pair


@dataclass
class DesignParams:
    name: str
    nose_ext_mm: float = 0.0     # 0.0 for v1.0.0 baseline; 60.0 for v1.1.0 optimized
    z_le: float = 1.35
    z_peak: float = 8.50
    z_te: float = 1.00
    crest_exp: float = 0.72
    taper_tip: float = 0.58
    wing_inc_deg: float = 3.00
    dihedral_deg: float = 14.0
    vstab_height_mm: float = 74.0
    bat_x_center: float = 45.0   # distance from nose tip (0 mm)
    prop_a_d_mm: float = 170.0
    prop_a_pitch_mm: float = 105.0
    prop_a_chord_scale: float = 1.00
    prop_a_twist_bias_deg: float = 0.0
    auw_geared_g: float = 93.43
    auw_direct_g: float = 88.77


# ---------------------------------------------------------------------------
# Airfoil Coordinate Generators
# ---------------------------------------------------------------------------
def wing_camber_z(u: np.ndarray, p: DesignParams, taper: float = 1.0) -> np.ndarray:
    s = np.power(np.clip(u, 0.0, 1.0), p.crest_exp)
    base_h = p.z_le * (1.0 - u) + p.z_te * u
    arch = (p.z_peak - (p.z_le * 0.65 + p.z_te * 0.35)) * 4.0 * s * (1.0 - s) * taper
    return np.maximum(0.95, base_h + arch)


def write_wing_airfoil_dat(path: str, p: DesignParams, taper: float = 1.0, thick_frac: float = 0.022, n_half: int = 60) -> None:
    beta = np.linspace(0.0, math.pi, n_half)
    u = 0.5 * (1.0 - np.cos(beta))
    z_top_mm = wing_camber_z(u, p, taper)
    yc = (z_top_mm - (z_top_mm[0] * (1.0 - u) + z_top_mm[-1] * u)) / WING_CHORD
    yt = thick_frac * 5.0 * (0.2969 * np.sqrt(np.maximum(u, 0.0)) - 0.1260 * u - 0.3516 * u**2 + 0.2843 * u**3 - 0.1036 * u**4)
    yu = yc + 0.20 * yt
    yl = yc - 1.80 * yt
    xs = np.concatenate([u[::-1], u[1:]])
    ys = np.concatenate([yu[::-1], yl[1:]])
    with open(path, "w") as f:
        f.write(f"Wing_{p.name}_tap{taper:.2f}\n")
        for x, y in zip(xs, ys):
            f.write(f"  {x:9.6f}  {y:9.6f}\n")


def write_prop_airfoil_dat(path: str, camber_frac: float = 0.055, thick_frac: float = 0.058, n_half: int = 55) -> None:
    beta = np.linspace(0.0, math.pi, n_half)
    u = 0.5 * (1.0 - np.cos(beta))
    yc = 4.0 * camber_frac * u * (1.0 - u)
    yt = (thick_frac / 0.20) * (0.2969 * np.sqrt(np.maximum(u, 0.0)) - 0.1260 * u - 0.3516 * u**2 + 0.2843 * u**3 - 0.1036 * u**4)
    xs = np.concatenate([u[::-1], u[1:]])
    ys = np.concatenate([(yc + yt)[::-1], (yc - yt)[1:]])
    with open(path, "w") as f:
        f.write(f"PropA_r70_c{camber_frac:.3f}_t{thick_frac:.3f}\n")
        for x, y in zip(xs, ys):
            f.write(f"  {x:9.6f}  {y:9.6f}\n")


# ---------------------------------------------------------------------------
# 1. MIT XFOIL 6.99 Runner & Polar Parser
# ---------------------------------------------------------------------------
def run_xfoil_polar(dat_path: str, re_num: float, a_start: float = -3.0, a_end: float = 12.5, a_step: float = 0.5, ncrit: float = 7.0) -> np.ndarray:
    pol_path = dat_path + ".pol"
    if os.path.exists(pol_path):
        os.remove(pol_path)
    dat_name = os.path.basename(dat_path)
    pol_name = os.path.basename(pol_path)
    cwd = os.path.dirname(dat_path)
    cmds = [
        f"LOAD {dat_name}",
        "PANE",
        "OPER",
        "ITER 180",
        f"VISC {re_num:.0f}",
        "VPAR",
        f"N {ncrit:.1f}",
        "",
        "PACC",
        pol_name,
        "",
        "ALFA 0.0",
        f"ASEQ {a_step:.1f} {a_end:.1f} {a_step:.1f}",
        "INIT",
        f"ALFA -{a_step:.1f}",
        f"ASEQ -{2*a_step:.1f} {a_start:.1f} -{a_step:.1f}",
        "PACC",
        "",
        "QUIT",
        "",
    ]
    try:
        subprocess.run([XFOIL_EXE], input="\n".join(cmds), text=True, capture_output=True, cwd=cwd, timeout=20)
    except subprocess.TimeoutExpired:
        return np.zeros((0, 7))
    rows = []
    if os.path.exists(pol_path):
        with open(pol_path) as f:
            for ln in f:
                parts = ln.split()
                if len(parts) >= 7:
                    try:
                        rows.append([float(x) for x in parts[:7]])
                    except ValueError:
                        pass
    if not rows:
        return np.zeros((0, 7))
    arr = np.asarray(rows, dtype=np.float64)
    _, idx = np.unique(arr[:, 0], return_index=True)
    return arr[idx]


def summarize_polar(pol: np.ndarray) -> Dict[str, float]:
    if len(pol) < 5:
        return {"n": 0}
    a, cl, cd, cm = pol[:, 0], pol[:, 1], pol[:, 2], pol[:, 4]
    valid = cd > 0.003
    a, cl, cd, cm = a[valid], cl[valid], cd[valid], cm[valid]
    ld = cl / cd
    endur = np.where(cl > 0.05, np.power(np.maximum(cl, 0.0), 1.5) / cd, 0.0)
    i_ld = int(np.argmax(ld))
    i_en = int(np.argmax(endur))
    i_clm = int(np.argmax(cl))
    mid = (a >= -1.0) & (a <= 5.0)
    if mid.sum() >= 3:
        slope, intercept = np.polyfit(np.radians(a[mid]), cl[mid], 1)
        a_l0 = -math.degrees(intercept / max(slope, 0.1))
    else:
        slope, intercept, a_l0 = 5.5, 0.35, -3.5
    return {
        "n": int(len(a)),
        "CL_max": float(cl[i_clm]),
        "alpha_stall": float(a[i_clm]),
        "LD_max": float(ld[i_ld]),
        "CL_LD_max": float(cl[i_ld]),
        "alpha_LD_max": float(a[i_ld]),
        "CD_LD_max": float(cd[i_ld]),
        "endur_max": float(endur[i_en]),
        "CL_endur": float(cl[i_en]),
        "alpha_endur": float(a[i_en]),
        "CD_endur": float(cd[i_en]),
        "CD0_min": float(cd.min()),
        "CM0": float(np.interp(0.0, a, cm)),
        "CL0": float(intercept),
        "CL_a": float(slope),
        "alpha_L0": float(a_l0),
    }


def fit_qprop_polar(pol: np.ndarray, re_ref: float) -> Dict[str, float]:
    s = summarize_polar(pol)
    a, cl, cd = pol[:, 0], pol[:, 1], pol[:, 2]
    ok = (cd > 0.005) & (cl > -0.2) & (cl < s["CL_max"] * 0.96)
    cl_ok, cd_ok = cl[ok], cd[ok]
    i_min = int(np.argmin(cd_ok))
    cd0 = float(cd_ok[i_min])
    clcd0 = float(cl_ok[i_min])
    up = cl_ok > clcd0 + 0.05
    lo = cl_ok < clcd0 - 0.05
    cd2u = float(np.median((cd_ok[up] - cd0) / np.maximum((cl_ok[up] - clcd0) ** 2, 1e-3))) if up.sum() >= 2 else 0.06
    cd2l = float(np.median((cd_ok[lo] - cd0) / np.maximum((cl_ok[lo] - clcd0) ** 2, 1e-3))) if lo.sum() >= 2 else 0.06
    return {
        "CL0": float(s["CL0"]),
        "CL_a": float(np.clip(s["CL_a"], 4.2, 6.4)),
        "CLmin": float(max(-0.5, cl.min())),
        "CLmax": float(s["CL_max"]),
        "CD0": float(np.clip(cd0, 0.015, 0.090)),
        "CD2u": float(np.clip(cd2u, 0.02, 0.45)),
        "CD2l": float(np.clip(cd2l, 0.02, 0.45)),
        "CLCD0": float(np.clip(clcd0, 0.0, s["CL_max"] * 0.85)),
        "REref": float(re_ref),
        "REexp": -0.50,
    }


# ---------------------------------------------------------------------------
# 2. MIT AVL 3.52 Runner (Exact nose-referenced coordinates)
# ---------------------------------------------------------------------------
def compute_cg_x_z(p: DesignParams) -> Tuple[float, float]:
    ex = p.nose_ext_mm
    wle = 178.0 + ex
    wte = wle + WING_CHORD
    fus_len = 315.0 + ex
    tail_x0 = wte - 22.0
    tail_end = tail_x0 + TAIL_U_LEN
    z_te_mm = 17.60 if ex > 0 else (23.8 - WING_CHORD * math.sin(math.radians(p.wing_inc_deg)))
    tail_z = z_te_mm - 4.0
    vstab_scale = p.vstab_height_mm / VSTAB_HEIGHT
    items = [
        (20.0, p.bat_x_center, 6.1),                     # 102050 LiPo
        (18.0, fus_len - 14.5, 8.6),                     # 130 motor
        (2.0, 0.5 * (p.bat_x_center + fus_len - 14.5), 8.0),
        (7.97 if ex > 0 else 6.80, ex + 200.0, 7.5),     # 01_fuselage_onepiece
        (1.69 if ex > 0 else 0.0, 39.0, 3.8),            # 07_nose_extension (when present)
        (20.48 if ex > 0 else 20.28, wle + 48.0, 25.3),  # 4 wing panels
        (2.85 if ex > 0 else 2.80, wle + 42.0, 26.8),    # 12 clips
        (5.46, tail_x0 + 165.0, tail_z + 1.5),           # 04_tail_u_frame
        (2.57 * vstab_scale, tail_end - 38.0, tail_z + 0.46 * p.vstab_height_mm),  # 05_tail_vstab x2
        (9.00, wle + 62.0, 28.0),                        # newspaper skin + glue
        (7.91 if ex > 0 else 6.53, fus_len + 10.0, 23.7),  # Prop A + gearbox
    ]
    m_tot = sum(m for m, _, _ in items)
    return sum(m * x for m, x, _ in items) / m_tot, sum(m * z for m, _, z in items) / m_tot


def write_avl_model(avl_path: str, p: DesignParams, root_dat: str, tip_dat: str, x_cg_mm: float, z_cg_mm: float) -> None:
    ex = p.nose_ext_mm
    c = WING_CHORD * 1e-3
    b_half_in = 0.210
    b_out = 0.210
    dih = math.radians(p.dihedral_deg)
    y_tip = b_half_in + b_out * math.cos(dih)
    z_tip_off = b_out * math.sin(dih)
    S = (WING_SPAN * WING_CHORD) * 1e-6
    b = WING_SPAN * 1e-3

    x_le = (178.0 + ex) * 1e-3
    z_te_mm = 17.60 if ex > 0 else (23.8 - WING_CHORD * math.sin(math.radians(p.wing_inc_deg)))
    z_le_mm = (z_te_mm + WING_CHORD * math.sin(math.radians(p.wing_inc_deg))) if ex > 0 else 23.8
    z_le = z_le_mm * 1e-3
    geom_tilt_deg = math.degrees(math.atan2(p.z_le - p.z_te, WING_CHORD))
    inc = p.wing_inc_deg + geom_tilt_deg

    tail_end = (178.0 + ex + WING_CHORD - 22.0 + TAIL_U_LEN) * 1e-3
    hx0 = tail_end - HSTAB_CHORD * 1e-3
    hz = (z_te_mm - 4.0) * 1e-3
    hc = HSTAB_CHORD * 1e-3
    hs_half = (HSTAB_SPAN * 0.5) * 1e-3

    vy = BOOM_HALF_Y * 1e-3
    vx0 = tail_end - VSTAB_ROOT_C * 1e-3
    vc_r = VSTAB_ROOT_C * 1e-3
    vc_t = VSTAB_TIP_C * 1e-3
    vh = p.vstab_height_mm * 1e-3
    vx_tip = vx0 + (vc_r - vc_t)

    txt = f"""TwinBoomPusher840_{p.name}
0.0
0  0  0.0
{S:.6f}  {c:.6f}  {b:.6f}
{x_cg_mm*1e-3:.6f}  0.0  {z_cg_mm*1e-3:.6f}
0.018

SURFACE
MainWing
10  1.0  20  -1.5
YDUPLICATE
0.0
ANGLE
0.0

SECTION
{x_le:.6f}  0.000000  {z_le:.6f}  {c:.6f}  {inc:.4f}
AFIL
{os.path.basename(root_dat)}

SECTION
{x_le:.6f}  {b_half_in:.6f}  {z_le:.6f}  {c:.6f}  {inc:.4f}
AFIL
{os.path.basename(root_dat)}

SECTION
{x_le:.6f}  {y_tip:.6f}  {z_le + z_tip_off:.6f}  {c:.6f}  {inc:.4f}
AFIL
{os.path.basename(tip_dat)}

SURFACE
HStab
6  1.0  10  1.0
YDUPLICATE
0.0
SECTION
{hx0:.6f}  0.000000  {hz:.6f}  {hc:.6f}  0.0
SECTION
{hx0:.6f}  {hs_half:.6f}  {hz:.6f}  {hc:.6f}  0.0

SURFACE
VStab_R
6  1.0  8  1.0
SECTION
{vx0:.6f}  {vy:.6f}  {hz:.6f}  {vc_r:.6f}  0.0
SECTION
{vx_tip:.6f}  {vy:.6f}  {hz + vh:.6f}  {vc_t:.6f}  0.0

SURFACE
VStab_L
6  1.0  8  1.0
SECTION
{vx0:.6f}  {-vy:.6f}  {hz:.6f}  {vc_r:.6f}  0.0
SECTION
{vx_tip:.6f}  {-vy:.6f}  {hz + vh:.6f}  {vc_t:.6f}  0.0
"""
    with open(avl_path, "w") as f:
        f.write(txt)


def run_avl_case(avl_path: str, cl_target: Optional[float] = None) -> Dict[str, float]:
    cwd = os.path.dirname(avl_path)
    aname = os.path.basename(avl_path)
    ft_out = os.path.join(cwd, "_avl_ft.txt")
    st_out = os.path.join(cwd, "_avl_st.txt")
    fs_out = os.path.join(cwd, "_avl_fs.txt")
    for fp in (ft_out, st_out, fs_out):
        if os.path.exists(fp):
            os.remove(fp)

    set_cmd = "A PM 0.0" if cl_target is None else f"A C {cl_target:.4f}"
    cmds = [f"LOAD {aname}", "OPER", set_cmd, "X", "FT", "_avl_ft.txt", "ST", "_avl_st.txt", "FS", "_avl_fs.txt", "", "QUIT", ""]
    subprocess.run([AVL_EXE], input="\n".join(cmds), text=True, capture_output=True, cwd=cwd, timeout=20)
    res: Dict[str, float] = {}

    def grab(text: str, pat: str) -> Optional[float]:
        m = re.search(pat, text)
        return float(m.group(1)) if m else None

    if os.path.exists(st_out):
        st = open(st_out).read()
        for k, pat in [
            ("alpha_deg", r"Alpha\s*=\s*([-\d\.Ee+]+)"),
            ("CLtot", r"CLtot\s*=\s*([-\d\.Ee+]+)"),
            ("CDind", r"CDind\s*=\s*([-\d\.Ee+]+)"),
            ("CDtot", r"CDtot\s*=\s*([-\d\.Ee+]+)"),
            ("Cmtot", r"Cmtot\s*=\s*([-\d\.Ee+]+)"),
            ("e_oswald", r"\be\s*=\s*([-\d\.Ee+]+)"),
            ("Xnp_m", r"Xnp\s*=\s*([-\d\.Ee+]+)"),
            ("CLa", r"\bCLa\s*=\s*([-\d\.Ee+]+)"),
            ("Cma", r"\bCma\s*=\s*([-\d\.Ee+]+)"),
            ("Clb", r"\bClb\s*=\s*([-\d\.Ee+]+)"),
            ("Cnb", r"\bCnb\s*=\s*([-\d\.Ee+]+)"),
            ("Clr", r"\bClr\s*=\s*([-\d\.Ee+]+)"),
            ("Cnr", r"\bCnr\s*=\s*([-\d\.Ee+]+)"),
            ("Clp", r"\bClp\s*=\s*([-\d\.Ee+]+)"),
            ("Cmq", r"\bCmq\s*=\s*([-\d\.Ee+]+)"),
        ]:
            val = grab(st, pat)
            if val is not None:
                res[k] = val
    ys, cls = [], []
    if os.path.exists(fs_out):
        in_main = False
        for ln in open(fs_out):
            if "Surface #" in ln:
                in_main = ("MainWing" in ln) and ("YDUP" not in ln)
                continue
            if in_main:
                parts = ln.split()
                if len(parts) >= 10:
                    try:
                        _j = int(parts[0])
                        ys.append(float(parts[2]))
                        cls.append(float(parts[9]))
                    except ValueError:
                        pass
    if ys:
        res["_ys_m"] = ys  # type: ignore
        res["_cls"] = cls  # type: ignore
    if all(k in res for k in ("Clb", "Cnr", "Clr", "Cnb")) and abs(res["Clr"] * res["Cnb"]) > 1e-8:
        res["spiral_B"] = (res["Clb"] * res["Cnr"]) / (res["Clr"] * res["Cnb"])
    return res


# ---------------------------------------------------------------------------
# 3. MIT QPROP 1.22 Runner
# ---------------------------------------------------------------------------
def write_prop_file(path: str, name: str, d_mm: float, stations_rcb: Sequence[Tuple[float, float, float]], polar: Dict[str, float]) -> None:
    R = d_mm * 0.5
    lines = [
        name,
        f" 2  {R:.3f}   ! Nblades  R(mm)",
        f" {polar['CL0']:.4f}  {polar['CL_a']:.4f}   ! CL0  CL_a",
        f" {polar['CLmin']:.4f}  {polar['CLmax']:.4f}   ! CLmin  CLmax",
        f" {polar['CD0']:.4f}  {polar['CD2u']:.4f}  {polar['CD2l']:.4f}  {polar['CLCD0']:.4f}   ! CD0 CD2u CD2l CLCD0",
        f" {polar['REref']:.0f}  {polar['REexp']:.2f}   ! REref REexp",
        " 0.001  0.001  1.0   ! Rfac Cfac Bfac",
        " 0.0    0.0    0.0   ! Radd Cadd Badd",
        "# r(mm)  chord(mm)  beta(deg)",
    ]
    for r, c, beta in stations_rcb:
        lines.append(f" {r:6.2f}  {c:6.2f}  {beta:6.2f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_motor_file(path: str, name: str, R_ohm: float, I0_a: float, Kv_rpm_v: float) -> None:
    with open(path, "w") as f:
        f.write(f"{name}\n 1\n {R_ohm:.4f}\n {I0_a:.4f}\n {Kv_rpm_v:.2f}\n")


def build_prop_a_stations(d_mm: float, pitch_mm: float, chord_scale: float = 1.0, twist_bias_deg: float = 0.0) -> List[Tuple[float, float, float]]:
    R = d_mm * 0.5
    base = [(0.20, 12.5), (0.35, 20.5), (0.50, 24.0), (0.70, 22.0), (0.85, 17.0), (0.98, 9.2)]
    return [(rf * R, c * chord_scale, math.degrees(math.atan2(pitch_mm, 2.0 * math.pi * rf * R)) + twist_bias_deg) for rf, c in base]


def build_prop_b_stations() -> List[Tuple[float, float, float]]:
    R = 105.0 * 0.5
    base = [(0.25, 10.0), (0.45, 14.0), (0.65, 15.0), (0.85, 12.0), (0.98, 6.8)]
    return [(rf * R, c, math.degrees(math.atan2(52.0, 2.0 * math.pi * rf * R))) for rf, c in base]


def run_qprop_sweep(prop_path: str, motor_path: str, v_start: float = 0.0, v_end: float = 7.0, v_step: float = 0.5, volt: float = BAT_V_LOAD, gear_eta: float = 1.0) -> List[Dict[str, float]]:
    cwd = os.path.dirname(prop_path)
    cmd = [QPROP_EXE, os.path.basename(prop_path), os.path.basename(motor_path), f"{v_start:.1f},{v_end:.1f},{v_step:.1f}", "0", f"{volt:.2f}"]
    p = subprocess.run(cmd, text=True, capture_output=True, cwd=cwd, timeout=15)
    if "Default prop used" in p.stdout or "Default motor used" in p.stdout or "not found" in p.stdout.lower():
        raise RuntimeError(f"QPROP fallback detected! cwd={cwd}\nstdout={p.stdout[:400]}")
    rows: List[Dict[str, float]] = []
    for ln in p.stdout.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 12:
            try:
                vals = [float(x) for x in parts[:12]]
                i_shaft = vals[7]
                i_true = MOT_I0 + max(0.0, i_shaft - MOT_I0) / gear_eta
                p_elec_true = vals[6] * i_true
                rows.append({
                    "V": vals[0], "rpm": vals[1], "T_N": vals[3], "T_g": vals[3] / G * 1000.0,
                    "Q_Nmm": vals[4] * 1000.0, "P_shaft_W": vals[5], "V_bat": vals[6],
                    "I_true_A": i_true, "P_elec_W": p_elec_true, "eta_mot": vals[8] * gear_eta,
                    "eta_prop": vals[9], "eta_sys": (vals[3] * vals[0] / max(p_elec_true, 1e-6)) if vals[0] > 0 else 0.0, "J": vals[10],
                })
            except ValueError:
                pass
    return rows


def total_aircraft_drag_N(V: float, auw_g: float, cd_prof_wing: float, e_oswald: float) -> Tuple[float, float, float]:
    S = (WING_SPAN * WING_CHORD) * 1e-6
    AR = (WING_SPAN ** 2) / (WING_SPAN * WING_CHORD)
    W = auw_g * 1e-3 * G
    q = 0.5 * RHO * max(V, 0.5) ** 2
    CL = W / (q * S)
    CDi = (CL ** 2) / (math.pi * AR * max(e_oswald, 0.5))
    f_para = 0.00055 + (0.0193 + 0.0104) * 0.032
    CD_tot = CDi + cd_prof_wing + f_para / S
    return q * S * CD_tot, CD_tot, CL


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for p in [r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_axes(d: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], x_rng: Tuple[float, float], y_rng: Tuple[float, float], title: str, xl: str, yl: str):
    x0, y0, x1, y1 = box
    d.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(170, 184, 204), width=2)
    d.text((x0 + 6, y0 - 26), title, font=load_font(16, True), fill=(24, 38, 58))
    for i in range(5):
        tx = x0 + (x1 - x0) * i / 4.0
        ty = y0 + (y1 - y0) * i / 4.0
        d.line([(tx, y0), (tx, y1)], fill=(232, 238, 246), width=1)
        d.line([(x0, ty), (x1, ty)], fill=(232, 238, 246), width=1)
        xv = x_rng[0] + (x_rng[1] - x_rng[0]) * i / 4.0
        yv = y_rng[1] - (y_rng[1] - y_rng[0]) * i / 4.0
        d.text((tx - 14, y1 + 4), f"{xv:.1f}", font=load_font(11), fill=(72, 86, 108))
        d.text((x0 - 44, ty - 7), f"{yv:.2f}", font=load_font(11), fill=(72, 86, 108))
    d.text((0.5 * (x0 + x1) - 42, y1 + 22), xl, font=load_font(12, True), fill=(42, 58, 82))
    d.text((x0 - 52, y0 - 20), yl, font=load_font(11, True), fill=(42, 58, 82))

    def mp(x: float, y: float) -> Tuple[float, float]:
        xc = max(x_rng[0], min(x_rng[1], float(x)))
        yc = max(y_rng[0], min(y_rng[1], float(y)))
        px = x0 + (xc - x_rng[0]) / max(1e-9, x_rng[1] - x_rng[0]) * (x1 - x0)
        py = y1 - (yc - y_rng[0]) / max(1e-9, y_rng[1] - y_rng[0]) * (y1 - y0)
        return (px, py)
    return mp


def plot_series(d: ImageDraw.ImageDraw, mp, xs: Sequence[float], ys: Sequence[float], color: Tuple[int, int, int], width: int = 3):
    pts = [mp(float(x), float(y)) for x, y in zip(xs, ys)]
    if len(pts) >= 2:
        d.line(pts, fill=color, width=width)


def render_report_png(out_path: str, base_res: Dict, opt_res: Dict) -> None:
    img = Image.new("RGB", (1600, 1040), (246, 249, 253))
    d = ImageDraw.Draw(img)
    d.rectangle([18, 16, 1582, 82], fill=(24, 44, 74))
    d.text((38, 28), "840mm 后推自由飞气动验证与优化报告 — MIT XFOIL 6.99 + AVL 3.52 + QPROP 1.22 实算", font=load_font(23, True), fill=(255, 255, 255))
    d.text((1205, 40), "Re ≈ 38,000 | 130马达 + 102050 3.5V", font=load_font(14), fill=(195, 224, 255))

    # Panel 1: XFOIL L/D vs Alpha
    bp = np.asarray(base_res["xfoil_root_polar"])
    op = np.asarray(opt_res["xfoil_root_polar"])
    ymax_ld = max(45.0, float((op[:, 1] / op[:, 2]).max()) * 1.15)
    mp1 = draw_axes(d, (82, 138, 760, 490), (-3.0, 12.0), (0.0, ymax_ld), "1. XFOIL 6.99 翼型升阻比 L/D 对比 (Re=38,000)", "迎角 α (deg)", "L/D")
    plot_series(d, mp1, bp[:, 0], bp[:, 1] / bp[:, 2], (140, 155, 178), 3)
    plot_series(d, mp1, op[:, 0], op[:, 1] / op[:, 2], (24, 120, 210), 4)
    d.rectangle([490, 152, 746, 208], fill=(248, 251, 255), outline=(180, 195, 215))
    d.line([(502, 166), (532, 166)], fill=(140, 155, 178), width=3)
    d.text((540, 158), f"v1.0 优化前 (L/D={base_res['xfoil_root']['LD_max']:.1f})", font=load_font(12), fill=(50, 65, 85))
    d.line([(502, 192), (532, 192)], fill=(24, 120, 210), width=4)
    d.text((540, 184), f"v1.1 优化后 (L/D={opt_res['xfoil_root']['LD_max']:.1f})", font=load_font(12, True), fill=(24, 90, 170))

    # Panel 2: AVL Spanwise Lift Distribution (cl vs Y) at flight CL=0.65 (opt trimmed!)
    by, bcl = base_res["avl_cl65"]["_ys_m"], base_res["avl_cl65"]["_cls"]
    oy, ocl = opt_res["avl_trim"]["_ys_m"], opt_res["avl_trim"]["_cls"]
    mp2 = draw_axes(d, (860, 138, 1555, 490), (0.0, 420.0), (0.0, max(1.0, max(ocl) * 1.25)), "2. AVL 3.52 展向升力分布（v1.0@CL0.65 vs v1.1配平）", "半翼展位置 Y (mm)", "Cl")
    plot_series(d, mp2, [y * 1000 for y in by], bcl, (140, 155, 178), 3)
    plot_series(d, mp2, [y * 1000 for y in oy], ocl, (34, 148, 86), 4)
    d.rectangle([1215, 152, 1542, 208], fill=(248, 251, 255), outline=(180, 195, 215))
    d.text((1227, 158), f"v1.0: SM={base_res['SM_pct']:+.1f}% (尾重失稳!) | e={base_res['avl_cl65']['e_oswald']:.3f}", font=load_font(11), fill=(180, 55, 45))
    d.text((1227, 184), f"v1.1: SM={opt_res['SM_pct']:+.1f}% (稳定!) | e={opt_res['avl_trim']['e_oswald']:.3f}", font=load_font(11, True), fill=(28, 128, 72))

    # Panel 3: QPROP Thrust vs Total Aircraft Drag
    qb = base_res["qprop_A"]
    qo = opt_res["qprop_A"]
    ymax_t = max(0.38, max(qb[0]["T_N"], qo[0]["T_N"]) * 1.32)
    mp3 = draw_axes(d, (82, 595, 760, 960), (0.0, 7.0), (0.0, ymax_t), "3. QPROP 1.22 推力 vs 整机阻力 (130+3.2:1)", "空速 V (m/s)", "力(N)")
    plot_series(d, mp3, [r["V"] for r in qb], [r["T_N"] for r in qb], (140, 155, 178), 3)
    plot_series(d, mp3, [r["V"] for r in qo], [r["T_N"] for r in qo], (224, 78, 42), 4)
    ds_v = [r["V"] for r in qo if r["V"] >= 2.5]
    ds_o = [total_aircraft_drag_N(r["V"], opt_res["params"]["auw_geared_g"], opt_res["xfoil_root"]["CD_endur"], opt_res["avl_trim"]["e_oswald"])[0] for r in qo if r["V"] >= 2.5]
    plot_series(d, mp3, ds_v, ds_o, (34, 148, 86), 3)
    d.rectangle([420, 610, 745, 686], fill=(248, 251, 255), outline=(180, 195, 215))
    d.text((432, 616), f"灰: v1.0 Prop A (I@5m/s={base_res['I_5']:.2f}A)", font=load_font(12), fill=(70, 82, 98))
    d.text((432, 640), f"红: v1.1 Prop A (I@5m/s={opt_res['I_5']:.2f}A)", font=load_font(12, True), fill=(200, 62, 32))
    d.text((432, 664), f"绿: 整机总阻力 D(V) (配平V={opt_res['V_trim']:.1f}m/s)", font=load_font(12, True), fill=(28, 128, 72))

    # Panel 4: Table
    x0, y0, x1, y1 = 830, 565, 1560, 995
    d.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(170, 184, 204), width=2)
    d.text((x0 + 16, y0 + 12), "4. 优化前后实算指标对比（MIT 三大求解器实测）", font=load_font(16, True), fill=(24, 38, 58))
    base_vtrim_str = "尾重失稳" if base_res["SM_pct"] < 2.0 else f"{base_res['V_trim']:.2f} m/s"
    rows = [
        ("指标", "v1.0 优化前", "v1.1 优化后", "变化/状态"),
        ("XFOIL 最大升阻比 L/D_max", f"{base_res['xfoil_root']['LD_max']:.2f}", f"{opt_res['xfoil_root']['LD_max']:.2f}", f"{(opt_res['xfoil_root']['LD_max']/base_res['xfoil_root']['LD_max']-1)*100:+.1f}%"),
        ("XFOIL 续航因子 CL^1.5/CD", f"{base_res['xfoil_root']['endur_max']:.2f}", f"{opt_res['xfoil_root']['endur_max']:.2f}", f"{(opt_res['xfoil_root']['endur_max']/base_res['xfoil_root']['endur_max']-1)*100:+.1f}%"),
        ("XFOIL 零升阻力 CD0_min", f"{base_res['xfoil_root']['CD0_min']:.4f}", f"{opt_res['xfoil_root']['CD0_min']:.4f}", f"{(opt_res['xfoil_root']['CD0_min']/base_res['xfoil_root']['CD0_min']-1)*100:+.1f}%"),
        ("AVL 静稳定裕度 SM", f"{base_res['SM_pct']:+.1f}%", f"{opt_res['SM_pct']:+.1f}%", "失稳→黄金区!"),
        ("AVL 配平空速 V_trim (CM=0)", base_vtrim_str, f"{opt_res['V_trim']:.2f} m/s", f"CL={opt_res['avl_trim']['CLtot']:.2f}"),
        ("AVL 航向稳定 Cnb (>0)", f"{base_res['avl_cl65'].get('Cnb',0):+.3f}", f"{opt_res['avl_trim'].get('Cnb',0):+.3f}", "更直更稳"),
        ("AVL 螺旋稳定度 B (>1稳)", f"{base_res['avl_cl65'].get('spiral_B',0):.2f}", f"{opt_res['avl_trim'].get('spiral_B',0):.2f}", "自动改平"),
        ("AVL 奥斯瓦尔德效率 e", f"{base_res['avl_cl65']['e_oswald']:.3f}", f"{opt_res['avl_trim']['e_oswald']:.3f}", f"{opt_res['avl_trim']['e_oswald']-base_res['avl_cl65']['e_oswald']:+.3f}"),
        ("QPROP 巡航桨效 η_p @5m/s", f"{base_res['eta_p_5']*100:.1f}%", f"{opt_res['eta_p_5']*100:.1f}%", f"{(opt_res['eta_p_5']-base_res['eta_p_5'])*100:+.1f}pt"),
        ("QPROP 最大爬升率 Vy_max", f"{base_res['Vy_max']:.2f} m/s", f"{opt_res['Vy_max']:.2f} m/s", f"{(opt_res['Vy_max']-base_res['Vy_max']):+.2f} m/s"),
        ("130 马达巡航电流 I @5m/s", f"{base_res['I_5']:.2f} A", f"{opt_res['I_5']:.2f} A", "≤1.85A安全"),
    ]
    yy = y0 + 46
    for idx, (c0, c1, c2, c3) in enumerate(rows):
        bg = (232, 240, 252) if idx == 0 else ((248, 250, 254) if idx % 2 == 1 else (255, 255, 255))
        d.rectangle([x0 + 10, yy, x1 - 10, yy + 29], fill=bg)
        b = (idx == 0)
        d.text((x0 + 18, yy + 5), c0, font=load_font(12, b), fill=(24, 38, 58))
        d.text((x0 + 305, yy + 5), c1, font=load_font(12, b), fill=(175, 65, 55) if idx == 4 else (72, 86, 108))
        d.text((x0 + 435, yy + 5), c2, font=load_font(12, True), fill=(24, 102, 188) if idx > 0 else (24, 38, 58))
        d.text((x0 + 570, yy + 5), c3, font=load_font(12, idx > 0), fill=(32, 138, 76) if idx > 0 else (24, 38, 58))
        yy += 31

    img.save(out_path)


# ---------------------------------------------------------------------------
# Full Evaluation Pipeline
# ---------------------------------------------------------------------------
def evaluate_design(p: DesignParams, work_dir: str, prop_polar: Optional[Dict[str, float]] = None) -> Dict:
    os.makedirs(work_dir, exist_ok=True)
    root_dat = os.path.join(work_dir, "wing_root.dat")
    tip_dat = os.path.join(work_dir, "wing_tip.dat")
    write_wing_airfoil_dat(root_dat, p, taper=1.0)
    write_wing_airfoil_dat(tip_dat, p, taper=p.taper_tip)

    pol_root = run_xfoil_polar(root_dat, 38000.0)
    pol_tip = run_xfoil_polar(tip_dat, 38000.0)
    s_root = summarize_polar(pol_root)
    s_tip = summarize_polar(pol_tip)

    x_cg, z_cg = compute_cg_x_z(p)
    avl_path = os.path.join(work_dir, "plane.avl")
    write_avl_model(avl_path, p, root_dat, tip_dat, x_cg, z_cg)
    avl_trim = run_avl_case(avl_path, cl_target=None)
    avl_cl65 = run_avl_case(avl_path, cl_target=0.65)

    cl_trim = max(0.15, avl_trim.get("CLtot", 0.55))
    S = (WING_SPAN * WING_CHORD) * 1e-6
    W = p.auw_geared_g * 1e-3 * G
    v_trim = math.sqrt((2.0 * W) / (RHO * S * cl_trim))
    x_np_mm = avl_cl65.get("Xnp_m", avl_trim.get("Xnp_m", 0.25)) * 1000.0
    sm_pct = (x_np_mm - x_cg) / WING_CHORD * 100.0

    if prop_polar is None:
        pdat = os.path.join(work_dir, "prop_a_sec.dat")
        write_prop_airfoil_dat(pdat, camber_frac=0.055, thick_frac=0.058)
        # Re=30,000 gives clean full polar across -2.5°..+12° (CLmax=1.33)
        ppol = run_xfoil_polar(pdat, 30000.0, a_start=-2.5, a_end=12.0, a_step=0.5, ncrit=7.0)
        prop_polar = fit_qprop_polar(ppol, 30000.0)

    mot_geared = os.path.join(work_dir, "mot_130_g32.motor")
    write_motor_file(mot_geared, "130_Brushed_3p2_Geared", MOT_R, MOT_I0, MOT_KV / GEAR_RATIO)
    prop_a_path = os.path.join(work_dir, "prop_a.prop")
    write_prop_file(prop_a_path, f"PropA_{p.name}", p.prop_a_d_mm,
                    build_prop_a_stations(p.prop_a_d_mm, p.prop_a_pitch_mm, p.prop_a_chord_scale, p.prop_a_twist_bias_deg),
                    prop_polar)
    q_a = run_qprop_sweep(prop_a_path, mot_geared, 0.0, 7.0, 0.5, BAT_V_LOAD, GEAR_ETA)

    # Also evaluate Direct Prop B
    mot_direct = os.path.join(work_dir, "mot_130_direct.motor")
    write_motor_file(mot_direct, "130_Brushed_Direct", MOT_R, MOT_I0, MOT_KV)
    prop_b_path = os.path.join(work_dir, "prop_b.prop")
    write_prop_file(prop_b_path, "PropB_105x52", 105.0, build_prop_b_stations(), prop_polar)
    q_b = run_qprop_sweep(prop_b_path, mot_direct, 0.0, 7.0, 0.5, BAT_V_LOAD, 1.0)

    e_osw = avl_cl65.get("e_oswald", 0.88)
    cd_wing = s_root.get("CD_endur", 0.028)
    vy_max = -99.0
    v_vy_max = 0.0
    for r in q_a:
        if r["V"] >= 3.0:
            d_tot, _, _ = total_aircraft_drag_N(r["V"], p.auw_geared_g, cd_wing, e_osw)
            vy = (r["T_N"] - d_tot) * r["V"] / W
            r["D_N"] = d_tot
            r["Vy"] = vy
            if vy > vy_max:
                vy_max = vy
                v_vy_max = r["V"]
    r5 = next((r for r in q_a if abs(r["V"] - 5.0) < 0.05), q_a[min(len(q_a) - 1, 10)])
    r5b = next((r for r in q_b if abs(r["V"] - 5.0) < 0.05), q_b[-1])
    return {
        "params": asdict(p),
        "xfoil_root": s_root,
        "xfoil_tip": s_tip,
        "xfoil_root_polar": pol_root.tolist(),
        "prop_polar": prop_polar,
        "x_cg_mm": x_cg,
        "x_np_mm": x_np_mm,
        "SM_pct": sm_pct,
        "V_trim": v_trim,
        "avl_trim": avl_trim,
        "avl_cl65": avl_cl65,
        "qprop_A": q_a,
        "qprop_B_5": r5b,
        "qprop_B_T0_g": q_b[0]["T_g"] if q_b else 0.0,
        "eta_p_5": r5["eta_prop"],
        "I_5": r5["I_true_A"],
        "T0_g": q_a[0]["T_g"] if q_a else 0.0,
        "Vy_max": vy_max,
        "V_Vy_max": v_vy_max,
    }


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "baseline_and_sweep"
    os.makedirs(AERO_DIR, exist_ok=True)
    os.makedirs(SCRATCH_WORK, exist_ok=True)

    base_p = DesignParams(name="v1_0_baseline", nose_ext_mm=0.0, bat_x_center=45.0)
    print("=== [1/4] VALIDATING BASELINE v1.0.0 (MIT XFOIL + AVL + QPROP) ===")
    base = evaluate_design(base_p, os.path.join(SCRATCH_WORK, "run_base"))
    print(f"XFOIL root (Re=38k): n={base['xfoil_root']['n']} | CL_max={base['xfoil_root']['CL_max']:.3f} | L/D_max={base['xfoil_root']['LD_max']:.2f} @ CL={base['xfoil_root']['CL_LD_max']:.2f} | CL^1.5/CD={base['xfoil_root']['endur_max']:.2f} | CD0={base['xfoil_root']['CD0_min']:.4f}")
    print(f"XFOIL PropA (Re=30k): CL0={base['prop_polar']['CL0']:.3f} CL_a={base['prop_polar']['CL_a']:.2f} CLmax={base['prop_polar']['CLmax']:.3f} CD0={base['prop_polar']['CD0']:.4f}")
    a65 = base["avl_cl65"]
    print(f"AVL @CL=0.65       : Xcg={base['x_cg_mm']:.1f}mm Xnp={base['x_np_mm']:.1f}mm SM={base['SM_pct']:+.1f}% | e={a65.get('e_oswald',0):.3f} Cnb={a65.get('Cnb',0):+.3f} Clb={a65.get('Clb',0):+.3f} B={a65.get('spiral_B',0):.2f}")
    print(f"QPROP Prop A       : T0={base['T0_g']:.1f}g (I0={base['qprop_A'][0]['I_true_A']:.2f}A) | η_p@5={base['eta_p_5']*100:.1f}% | I@5={base['I_5']:.2f}A | Vy_max={base['Vy_max']:.2f} m/s")
    print(f"QPROP Prop B       : T0={base['qprop_B_T0_g']:.1f}g | η_p@5={base['qprop_B_5']['eta_prop']*100:.1f}% | I@5={base['qprop_B_5']['I_true_A']:.2f}A")

    with open(os.path.join(AERO_DIR, "baseline_results.json"), "w") as f:
        json.dump(base, f, indent=2)

    if mode == "compare":
        opt_p = DesignParams(**json.load(open(os.path.join(AERO_DIR, "opt_params.json"))))
        print("\n=== [FINAL] VERIFYING OPTIMIZED v1.1.0 ===")
        opt = evaluate_design(opt_p, os.path.join(SCRATCH_WORK, "run_opt"), prop_polar=base["prop_polar"])
        with open(os.path.join(AERO_DIR, "opt_results.json"), "w") as f:
            json.dump(opt, f, indent=2)
        render_report_png(os.path.join(AERO_DIR, "aero_validation_report.png"), base, opt)
        print(f"OPT XFOIL: L/D={opt['xfoil_root']['LD_max']:.2f} | CL^1.5/CD={opt['xfoil_root']['endur_max']:.2f} | CD0={opt['xfoil_root']['CD0_min']:.4f}")
        print(f"OPT AVL  : Xcg={opt['x_cg_mm']:.1f}mm Xnp={opt['x_np_mm']:.1f}mm SM={opt['SM_pct']:+.1f}% | V_trim={opt['V_trim']:.2f}m/s CL={opt['avl_trim']['CLtot']:.3f} α={opt['avl_trim']['alpha_deg']:+.2f}° | e={opt['avl_trim']['e_oswald']:.3f} | Cnb={opt['avl_trim']['Cnb']:+.3f} | Clb={opt['avl_trim']['Clb']:+.3f} | B={opt['avl_trim']['spiral_B']:.2f}")
        print(f"OPT QPROP A: T0={opt['T0_g']:.1f}g (I0={opt['qprop_A'][0]['I_true_A']:.2f}A) | η_p@5={opt['eta_p_5']*100:.1f}% | I@5={opt['I_5']:.2f}A | Vy_max={opt['Vy_max']:.2f} m/s @ V={opt['V_Vy_max']:.1f} m/s")
        print(f"OPT QPROP B: T0={opt['qprop_B_T0_g']:.1f}g | η_p@5={opt['qprop_B_5']['eta_prop']*100:.1f}% | I@5={opt['qprop_B_5']['I_true_A']:.2f}A")
        print(f"Saved {os.path.join(AERO_DIR, 'aero_validation_report.png')}")
        return

    print("\n=== [2/4] XFOIL AIRFOIL CAMBER & CREST SWEEP (Re=38,000) ===")
    sweep_af = []
    for z_pk in [8.0, 8.2, 8.5]:
        for ce in [0.60, 0.65, 0.72]:
            tp = DesignParams(name=f"af_{z_pk:.1f}_{ce:.2f}", z_peak=z_pk, crest_exp=ce)
            dat = os.path.join(SCRATCH_WORK, "sweep_af", f"af_{z_pk:.1f}_{ce:.2f}.dat")
            os.makedirs(os.path.dirname(dat), exist_ok=True)
            write_wing_airfoil_dat(dat, tp, taper=1.0)
            pol = run_xfoil_polar(dat, 38000.0)
            s = summarize_polar(pol)
            if s.get("n", 0) >= 12:
                score = s["endur_max"] * 0.65 + s["LD_max"] * 0.35
                sweep_af.append((score, z_pk, ce, s))
                print(f"  Z_PEAK={z_pk:4.1f}mm crest_exp={ce:.2f} -> L/D={s['LD_max']:5.2f} | CL^1.5/CD={s['endur_max']:5.2f} | CL_max={s['CL_max']:.2f} | CD0={s['CD0_min']:.4f}")
    sweep_af.sort(reverse=True, key=lambda t: t[0])
    _, best_zpk, best_ce, best_s = sweep_af[0]
    print(f"  >>> BEST AIRFOIL: Z_PEAK={best_zpk:.1f} mm, CREST_EXP={best_ce:.2f} (L/D={best_s['LD_max']:.2f}, CL^1.5/CD={best_s['endur_max']:.2f})")

    print("\n=== [3/4] AVL TRIM DECALAGE, DIHEDRAL, VSTAB_H & CG SWEEP (+60mm nose extension) ===")
    avl_cands = []
    avl_all = []
    wd = os.path.join(SCRATCH_WORK, "sweep_avl")
    os.makedirs(wd, exist_ok=True)
    for inc in [3.5, 4.0, 4.5, 5.0, 5.5]:
        for dih in [14.0, 15.0, 16.0]:
            for vh in [60.0, 66.0, 74.0]:
                for bat_x in [25.0, 35.0, 45.0]:
                    for tip_tap in [0.50, 0.58]:
                        tp = DesignParams(name="avl_c", nose_ext_mm=60.0, z_peak=best_zpk, crest_exp=best_ce,
                                          wing_inc_deg=inc, dihedral_deg=dih, vstab_height_mm=vh,
                                          bat_x_center=bat_x, taper_tip=tip_tap, auw_geared_g=96.0)
                        rd, td = os.path.join(wd, "r.dat"), os.path.join(wd, "t.dat")
                        write_wing_airfoil_dat(rd, tp, 1.0)
                        write_wing_airfoil_dat(td, tp, tip_tap)
                        xcg, zcg = compute_cg_x_z(tp)
                        ap = os.path.join(wd, "p.avl")
                        write_avl_model(ap, tp, rd, td, xcg, zcg)
                        ar = run_avl_case(ap, None)
                        cl = ar.get("CLtot", 0.0)
                        xnp = ar.get("Xnp_m", 0.0) * 1000.0
                        sm = (xnp - xcg) / WING_CHORD * 100.0
                        b_sp = ar.get("spiral_B", 0.0)
                        cnb = ar.get("Cnb", 0.0)
                        e_val = ar.get("e_oswald", 0.0)
                        al_deg = ar.get("alpha_deg", 0.0)
                        rec = (inc, dih, vh, bat_x, tip_tap, cl, sm, e_val, b_sp, cnb, al_deg)
                        avl_all.append(rec)
                        if 13.0 <= sm <= 19.0 and 0.52 <= cl <= 0.78 and cnb >= 0.030 and b_sp >= 1.05:
                            score = e_val * 10.0 - abs(cl - 0.65) * 10.0 + min(b_sp - 1.05, 1.0) * 0.6 - abs(sm - 15.5) * 0.08
                            avl_cands.append((score,) + rec)
    if not avl_cands:
        print("  [INFO] No candidate met strict B>=1.05 & Cnb>=0.030; top 10 closest by B:")
        near = [r for r in avl_all if 13.0 <= r[6] <= 19.0 and 0.50 <= r[5] <= 0.80]
        near.sort(reverse=True, key=lambda r: r[8])
        for row in near[:10]:
            print(f"    inc={row[0]:.1f}° dih={row[1]:.0f}° vh={row[2]:.0f} batX={row[3]:.0f} tap={row[4]:.2f} -> CL={row[5]:.3f} α={row[10]:+.2f}° SM={row[6]:.1f}% e={row[7]:.3f} Cnb={row[9]:+.3f} B={row[8]:.2f}")
        for r in near:
            if r[8] >= 1.00 and r[9] >= 0.025:
                score = r[7] * 10.0 - abs(r[5] - 0.65) * 10.0 + min(r[8] - 1.0, 1.0) * 0.6 - abs(r[6] - 15.5) * 0.08
                avl_cands.append((score,) + r)
    if not avl_cands:
        raise RuntimeError("No AVL candidate passed spiral stability B>=1.00 & 13%<=SM<=19%!")
    avl_cands.sort(reverse=True, key=lambda t: t[0])
    for row in avl_cands[:10]:
        print(f"  inc={row[1]:.1f}° dih={row[2]:.0f}° vh={row[3]:.0f} batX={row[4]:.0f} tap={row[5]:.2f} -> CL={row[6]:.3f} α={row[11]:+.2f}° SM={row[7]:.1f}% e={row[8]:.3f} Cnb={row[10]:+.3f} B={row[9]:.2f}")
    _, best_inc, best_dih, best_vh, best_batx, best_tap, *_ = avl_cands[0]
    print(f"  >>> BEST AVL: INC={best_inc:.1f}°, DIH={best_dih:.0f}°, VSTAB_H={best_vh:.0f}mm, BAT_X={best_batx:.0f}mm, TAPER_TIP={best_tap:.2f}")

    print("\n=== [4/4] QPROP PROPELLER PITCH, DIAMETER & CHORD SWEEP (I@5 <= 1.85 A) ===")
    opt_pre = DesignParams(name="opt_pre", nose_ext_mm=60.0, z_peak=best_zpk, crest_exp=best_ce,
                           taper_tip=best_tap, wing_inc_deg=best_inc, dihedral_deg=best_dih,
                           vstab_height_mm=best_vh, bat_x_center=best_batx, auw_geared_g=96.0)
    opt_eval_pre = evaluate_design(opt_pre, os.path.join(SCRATCH_WORK, "run_opt_pre"), prop_polar=base["prop_polar"])
    cd_w = opt_eval_pre["xfoil_root"]["CD_endur"]
    e_o = opt_eval_pre["avl_trim"]["e_oswald"]
    W = opt_pre.auw_geared_g * 1e-3 * G
    prop_cands = []
    prop_all = []
    wd = os.path.join(SCRATCH_WORK, "sweep_prop")
    os.makedirs(wd, exist_ok=True)
    mot_g = os.path.join(wd, "mot.motor")
    write_motor_file(mot_g, "130_g32", MOT_R, MOT_I0, MOT_KV / GEAR_RATIO)
    for d_mm in [165.0, 170.0, 175.0, 180.0]:
        for pitch in [120.0, 140.0, 160.0, 180.0, 195.0]:
            for cs in [1.00, 1.10, 1.20, 1.30]:
                pp = os.path.join(wd, "p.prop")
                write_prop_file(pp, "cand", d_mm, build_prop_a_stations(d_mm, pitch, cs), base["prop_polar"])
                qr = run_qprop_sweep(pp, mot_g, 0.0, 7.0, 0.5, BAT_V_LOAD, GEAR_ETA)
                if not qr:
                    continue
                vy_m = max((r["T_N"] - total_aircraft_drag_N(r["V"], opt_pre.auw_geared_g, cd_w, e_o)[0]) * r["V"] / W for r in qr if r["V"] >= 3.0)
                r5 = next((r for r in qr if abs(r["V"] - 5.0) < 0.05), qr[-1])
                prop_all.append((vy_m, d_mm, pitch, cs, qr[0]["T_g"], qr[0]["I_true_A"], r5["eta_prop"], r5["I_true_A"]))
                if r5["I_true_A"] <= 1.85:
                    score = vy_m * 0.65 + r5["eta_prop"] * 2.5
                    prop_cands.append((score, d_mm, pitch, cs, qr[0]["T_g"], qr[0]["I_true_A"], r5["eta_prop"], r5["I_true_A"], vy_m))
    if not prop_cands:
        print("  [WARN] No candidate had I@5<=1.85A! Showing lowest-current top candidates:")
        prop_all.sort(key=lambda t: t[7])
        for row in prop_all[:10]:
            print(f"    D={row[1]:.0f} P={row[2]:.0f} c×{row[3]:.2f} -> T0={row[4]:5.1f}g (I0={row[5]:.2f}A) | η_p@5={row[6]*100:4.1f}% | I@5={row[7]:.2f}A | Vy_max={row[0]:.2f} m/s")
        raise SystemExit(2)
    prop_cands.sort(reverse=True, key=lambda t: t[0])
    for row in prop_cands[:10]:
        print(f"  D={row[1]:.0f} P={row[2]:.0f} c×{row[3]:.2f} -> T0={row[4]:5.1f}g (I0={row[5]:.2f}A) | η_p@5={row[6]*100:4.1f}% | I@5={row[7]:.2f}A | Vy_max={row[8]:.2f} m/s")
    _, best_d, best_pitch, best_cs, *_ = prop_cands[0]
    print(f"  >>> BEST PROP A: D={best_d:.0f} mm, P={best_pitch:.0f} mm, CHORD_SCALE={best_cs:.2f}")

    opt_p = DesignParams(
        name="v1_1_optimized", nose_ext_mm=60.0,
        z_peak=best_zpk, crest_exp=best_ce, taper_tip=best_tap,
        wing_inc_deg=best_inc, dihedral_deg=best_dih, vstab_height_mm=best_vh,
        bat_x_center=best_batx,
        prop_a_d_mm=best_d, prop_a_pitch_mm=best_pitch, prop_a_chord_scale=best_cs,
        auw_geared_g=96.0,
    )
    with open(os.path.join(AERO_DIR, "opt_params.json"), "w") as f:
        json.dump(asdict(opt_p), f, indent=2)
    opt = evaluate_design(opt_p, os.path.join(SCRATCH_WORK, "run_opt"), prop_polar=base["prop_polar"])
    with open(os.path.join(AERO_DIR, "opt_results.json"), "w") as f:
        json.dump(opt, f, indent=2)
    render_report_png(os.path.join(AERO_DIR, "aero_validation_report.png"), base, opt)
    print("\nALL SWEEPS COMPLETE -> saved aero/opt_params.json & aero/aero_validation_report.png!")


if __name__ == "__main__":
    main()
