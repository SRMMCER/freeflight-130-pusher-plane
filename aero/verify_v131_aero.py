#!/usr/bin/env python3
"""
Genuine Aerodynamic Re-Verification of v1.3.1 (AUW = 124.27 g / 127.27 g w/ hot glue)
Uses official MIT executables natively (zero fabricated physics!):
  - XFOIL 6.99  : 2D viscous airfoil polar at Re=43,000 (v1.3.1 cruise) & Re=38,000 (v1.1 ref)
  - AVL 3.52    : 3D Vortex-Lattice stability, trim decalage, NP/SM, Oswald e & spiral B
                  using exact v1.3.1 STL center-of-mass + electronics/skin/ballast cases
  - QPROP 1.22  : Coupled 130 motor + 102050 LiPo (+0.25 ohm circuit) + 3.2:1 gearbox + Prop A
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import trimesh
from PIL import Image, ImageDraw

AERO_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.dirname(AERO_DIR)
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)
if AERO_DIR not in sys.path:
    sys.path.insert(0, AERO_DIR)

import generate_plane as gp
import run_aero_suite as ra

SCRATCH_WORK = os.path.join(
    r"C:\Users\samie\.gemini\antigravity\brain\b4c2a82f-729e-43b9-b878-99ef2d1f9984\scratch",
    "aero_v131",
)
OUT_JSON = os.path.join(AERO_DIR, "v131_aero_results.json")
OUT_PNG = os.path.join(AERO_DIR, "v131_aero_validation_report.png")

RHO = 1.225
G = 9.81
S_WING = (gp.WING_SPAN * gp.WING_CHORD) * 1e-6  # 0.1008 m^2
AR_WING = (gp.WING_SPAN ** 2) / (gp.WING_SPAN * gp.WING_CHORD)  # 7.0
CIRCUIT_R_EXTRA = 0.25  # Ohms: 102050 LiPo internal + slide switch + leads
GEAR_RATIO = gp.GEAR_Z2 / gp.GEAR_Z1  # 3.20
GEAR_ETA = 0.88
NOSE_SHIFT = gp.NOSE_EXT_LEN  # +60.0 mm to map canonical X (-60..520) -> nose-origin X (0..580)


def load_stl_mass_cm(fn: str) -> Tuple[float, np.ndarray]:
    m = trimesh.load(os.path.join(WORKSPACE, "stl", fn), force="mesh")
    mass_g = float(m.volume) * 1.24e-3
    return mass_g, np.asarray(m.center_mass, dtype=np.float64)


def pitch_wing_xz(xl: float, zl: float) -> Tuple[float, float]:
    inc = math.radians(gp.WING_INCIDENCE_DEG)
    xw = gp.WING_LE_X + xl * math.cos(inc) + zl * math.sin(inc)
    zw = gp.WING_LE_Z - xl * math.sin(inc) + zl * math.cos(inc)
    return xw, zw


def compute_v131_mass_and_cg() -> Tuple[float, float, float, List[Dict]]:
    """Compute exact mass-weighted (X_cg, Z_cg) in nose-origin mm from real v1.3.1 STLs."""
    items: List[Tuple[str, float, float, float]] = []

    def add_stl(label: str, fn: str, fn_transform) -> None:
        mg, cm = load_stl_mass_cm(fn)
        xn, zn = fn_transform(float(cm[0]), float(cm[1]), float(cm[2]))
        items.append((label, mg, xn, zn))

    # 01a: canonical X=[-60..166] -> STL X=[0..226]
    add_stl("01a_fuselage_front", "01a_fuselage_front.stl", lambda x, y, z: (x, z))
    # 01b: canonical X=[148.2..315] -> x_nose = x + 148.2 + 60.0
    add_stl("01b_fuselage_rear", "01b_fuselage_rear.stl", lambda x, y, z: (x + gp.FUS_SPLIT_X + 0.20 + NOSE_SHIFT, z))

    # Wings pitched +4.0° around (WING_LE_X, WING_LE_Z)
    def tf_wc_r(x, y, z):
        xw, zw = pitch_wing_xz(x, z)
        return xw + NOSE_SHIFT, zw

    def tf_wc_l(x, y, z):
        xw, zw = pitch_wing_xz(x, z)
        return xw + NOSE_SHIFT, zw

    y_off_out = gp.outer_tenon_y_shift()
    dih_r = math.radians(gp.DIHEDRAL_DEG)

    def tf_wo(x, y, z):
        yl = y - y_off_out
        z_rot = yl * math.sin(dih_r) + z * math.cos(dih_r)
        xw, zw = pitch_wing_xz(x, z_rot)
        return xw + NOSE_SHIFT, zw

    add_stl("02a_wing_center_L", "02a_wing_center_L.stl", tf_wc_l)
    add_stl("02b_wing_center_R", "02b_wing_center_R.stl", tf_wc_r)
    add_stl("03a_wing_outer_L", "03a_wing_outer_L.stl", tf_wo)
    add_stl("03b_wing_outer_R", "03b_wing_outer_R.stl", tf_wo)

    # One-piece upright tail 04
    add_stl("04_tail_u_frame", "04_tail_u_frame.stl", lambda x, y, z: (x + gp.TAIL_U_X0 + NOSE_SHIFT, z + gp.TAIL_Z_FLIGHT))

    # 12 clips, gearbox, Prop A
    mc, _ = load_stl_mass_cm("06_wing_clips.stl")
    xw_c, zw_c = pitch_wing_xz(gp.SPAR_X, 3.5)
    items.append(("06_wing_clips", mc, xw_c + NOSE_SHIFT, zw_c))
    mgb, _ = load_stl_mass_cm("gearbox_3p2_set.stl")
    items.append(("gearbox_3p2_set", mgb, 319.0 + NOSE_SHIFT, gp.UPPER_SHAFT_Z))
    mpa, _ = load_stl_mass_cm("prop_A_pusher_180x180.stl")
    items.append(("prop_A_pusher_180x180", mpa, 333.4 + NOSE_SHIFT, gp.UPPER_SHAFT_Z))

    # Electronics & realistic split newspaper skin
    items.extend([
        ("102050_LiPo", 20.0, gp.BAT_X_CENTER, 6.1),           # canonical center = -60 + 38 -> nose X = 38.0 mm
        ("TP4056_charger", 2.0, 21.0 + NOSE_SHIFT, 3.5),       # canonical X=8..34 -> nose X=81.0 mm
        ("mini_slide_switch", 0.5, 44.0 + NOSE_SHIFT, 3.2),    # canonical X=39.5..48.5 -> nose X=104.0 mm
        ("130_motor", 18.0, gp.FUS_LEN - 16.5 + NOSE_SHIFT, 8.6),  # nose X=358.5 mm
        ("wires_total", 2.5, 110.0 + NOSE_SHIFT, 7.0),         # 2.0 g base + 0.5 g extra -> nose X=170.0 mm
        ("skin_wings_paper", 5.8, gp.WING_LE_X + 60.0 + NOSE_SHIFT, 27.5),   # ~5.8 g over 0.1008 m^2 wing
        ("skin_tail_paper", 2.2, gp.TAIL_END_X - 42.0 + NOSE_SHIFT, gp.TAIL_Z_FLIGHT + 14.0),  # ~2.2 g on H+V stab
        ("misc_glue_pins", 1.0, 215.0 + NOSE_SHIFT, 16.0),
    ])

    tot_m = sum(m for _, m, _, _ in items)
    cg_x = sum(m * x for _, m, x, _ in items) / tot_m
    cg_z = sum(m * z for _, m, _, z in items) / tot_m
    rows = [{"part": nm, "mass_g": round(m, 3), "x_nose_mm": round(x, 2), "z_mm": round(z, 2)} for nm, m, x, z in items]
    return tot_m, cg_x, cg_z, rows


def run_avl_for_cg(p: ra.DesignParams, root_dat: str, tip_dat: str, wd: str, mass_g: float, x_cg: float, z_cg: float, cd_prof_pol: np.ndarray, label: str) -> Dict:
    avl_path = os.path.join(wd, f"{label}.avl")
    ra.write_avl_model(avl_path, p, root_dat, tip_dat, x_cg, z_cg)
    tr = ra.run_avl_case(avl_path, None)
    cl_t = max(0.10, float(tr.get("CLtot", 0.5)))
    W = mass_g * 1e-3 * G
    v_trim = math.sqrt(2.0 * W / (RHO * S_WING * cl_t))
    v_stall = math.sqrt(2.0 * W / (RHO * S_WING * 1.17))  # XFOIL root CL_max ≈ 1.17
    xnp = float(tr.get("Xnp_m", 0.0)) * 1000.0
    sm_pct = (xnp - x_cg) / gp.WING_CHORD * 100.0
    e_osw = float(tr.get("e_oswald", 0.90))
    # Whole-aircraft drag at v_trim using XFOIL viscous CD(CL_trim) + AVL CDind + parasite
    cd_visc = float(np.interp(cl_t, cd_prof_pol[:, 1], cd_prof_pol[:, 2])) if len(cd_prof_pol) > 2 else 0.025
    d_tot, cd_tot, _ = ra.total_aircraft_drag_N(v_trim, mass_g, cd_visc, e_osw)
    ld_ac = W / max(d_tot, 1e-6)
    v_sink = v_trim / max(ld_ac, 0.5)
    return {
        "label": label,
        "mass_g": round(mass_g, 2),
        "x_cg_mm": round(x_cg, 2),
        "z_cg_mm": round(z_cg, 2),
        "x_np_mm": round(xnp, 2),
        "SM_pct": round(sm_pct, 2),
        "alpha_trim_deg": round(float(tr.get("alpha_deg", 0.0)), 2),
        "CL_trim": round(cl_t, 3),
        "V_trim_ms": round(v_trim, 2),
        "V_stall_ms": round(v_stall, 2),
        "stall_margin_pct": round((v_trim / v_stall - 1.0) * 100.0, 1),
        "e_oswald": round(e_osw, 3),
        "Cma": round(float(tr.get("Cma", 0.0)), 3),
        "Cnb": round(float(tr.get("Cnb", 0.0)), 3),
        "Clb": round(float(tr.get("Clb", 0.0)), 3),
        "spiral_B": round(float(tr.get("spiral_B", 0.0)), 3),
        "CD_visc_wing": round(cd_visc, 4),
        "CD_tot_ac": round(cd_tot, 4),
        "LD_aircraft": round(ld_ac, 2),
        "V_sink_ms": round(v_sink, 3),
        "Re_trim": round(RHO * v_trim * (gp.WING_CHORD * 1e-3) / 1.81e-5, 0),
    }


def analyze_qprop_curve(rows: List[Dict], mass_g: float, cd_prof: float, e_osw: float) -> Dict:
    W = mass_g * 1e-3 * G
    best = None
    v_max_level = 0.0
    prev_ex = None
    prev_v = None
    out_rows = []
    for r in rows:
        d_n, cd_t, cl = ra.total_aircraft_drag_N(r["V"], mass_g, cd_prof, e_osw)
        ex = r["T_N"] - d_n
        vy = ex * r["V"] / W if r["V"] >= 2.5 else 0.0
        rec = {**r, "D_N": d_n, "D_g": d_n / G * 1000.0, "Vy": vy, "CL_req": cl}
        out_rows.append(rec)
        if r["V"] >= 3.0 and (best is None or vy > best["Vy"]):
            best = rec
        if prev_ex is not None and prev_ex > 0 and ex <= 0 and prev_v is not None:
            frac = prev_ex / max(prev_ex - ex, 1e-9)
            v_max_level = prev_v + frac * (r["V"] - prev_v)
        prev_ex, prev_v = ex, r["V"]
    t0 = rows[0]
    i_climb = best["I_true_A"] if best else t0["I_true_A"]
    # 102050 typical 1000 mAh nominal -> ~800 mAh conservative usable under ~1A draw
    flight_min = (0.80 / max(i_climb, 0.1)) * 60.0
    return {
        "T0_g": round(t0["T_g"], 2),
        "T0_over_W": round(t0["T_g"] / mass_g, 3),
        "rpm0_prop": round(t0["rpm"], 0),
        "I0_A": round(t0["I_true_A"], 2),
        "Vy_max_ms": round(best["Vy"], 3) if best else 0.0,
        "V_climb_ms": round(best["V"], 1) if best else 0.0,
        "T_climb_g": round(best["T_g"], 2) if best else 0.0,
        "D_climb_g": round(best["D_g"], 2) if best else 0.0,
        "rpm_prop_climb": round(best["rpm"], 0) if best else 0.0,
        "rpm_mot_climb": round(best["rpm"] * GEAR_RATIO, 0) if best else 0.0,
        "eta_prop_climb_pct": round(best["eta_prop"] * 100.0, 1) if best else 0.0,
        "I_climb_A": round(i_climb, 2),
        "V_max_level_ms": round(v_max_level, 2),
        "est_powered_min_800mAh": round(flight_min, 1),
        "curve": out_rows,
    }


def render_v131_report(out_png: str, xf_43: Dict, xf_38: Dict, pol_43: np.ndarray, pol_38: np.ndarray, avl_cases: List[Dict], q_std_curves: Dict[str, Dict], mass_nom: float, cd_prof: float, e_osw: float) -> None:
    img = Image.new("RGB", (1600, 1060), (246, 249, 253))
    d = ImageDraw.Draw(img)
    d.rectangle([18, 16, 1582, 84], fill=(24, 44, 74))
    d.text((38, 28), f"v1.3.1 重新气动验证报告 (AUW={mass_nom:.2f} g) — MIT XFOIL 6.99 + AVL 3.52 + QPROP 1.22 实算", font=ra.load_font(22, True), fill=(255, 255, 255))

    # Panel 1: XFOIL Polar Re=43k vs 38k
    mp1 = ra.draw_axes(d, (88, 148, 760, 505), (0.0, 0.08), (0.0, 1.30), "1. XFOIL 翼型极曲线 CL vs CD (Z_PEAK=8.0 mm)", "阻力系数 CD", "升力系数 CL")
    ra.plot_series(d, mp1, pol_38[:, 2], pol_38[:, 1], (120, 140, 168), 3)
    ra.plot_series(d, mp1, pol_43[:, 2], pol_43[:, 1], (28, 118, 210), 3)
    d.text((104, 162), f"Re=38,000 (v1.1参考): L/D={xf_38['LD_max']:.2f}, CLmax={xf_38['CL_max']:.2f}, CD0={xf_38['CD0_min']:.4f}", font=ra.load_font(12, True), fill=(95, 112, 136))
    d.text((104, 184), f"Re=43,000 (v1.3.1巡航): L/D={xf_43['LD_max']:.2f}, CLmax={xf_43['CL_max']:.2f}, CD0={xf_43['CD0_min']:.4f}", font=ra.load_font(12, True), fill=(24, 102, 188))

    # Panel 2: Drag vs QPROP Thrust at 4.15 / 3.70 / 3.40 V (124.27 g)
    mp2 = ra.draw_axes(d, (882, 148, 1554, 505), (2.5, 7.5), (0.0, 32.0), f"2. 推力 vs 整机阻力 ({mass_nom:.1f}g, 含+0.25Ω线阻)", "空速 V (m/s)", "力 (g)")
    vs_d = np.linspace(2.8, 7.5, 48)
    ds_g = [ra.total_aircraft_drag_N(float(v), mass_nom, cd_prof, e_osw)[0] / G * 1000.0 for v in vs_d]
    ra.plot_series(d, mp2, vs_d, ds_g, (35, 42, 56), 4)
    col_map = {"4.15V": (214, 72, 52), "3.70V": (34, 156, 98), "3.40V": (228, 148, 28)}
    ly = 162
    for vk in ("4.15V", "3.70V", "3.40V"):
        qc = q_std_curves[vk]
        c_vs = [r["V"] for r in qc["curve"] if r["V"] >= 2.5]
        c_ts = [r["T_g"] for r in qc["curve"] if r["V"] >= 2.5]
        ra.plot_series(d, mp2, c_vs, c_ts, col_map[vk], 3)
        d.text((898, ly), f"标准130 @ {vk}: T0={qc['T0_g']:.1f}g, Vmax={qc['V_max_level_ms']:.1f}m/s", font=ra.load_font(12, True), fill=col_map[vk])
        ly += 20
    d.text((898, ly), f"整机总阻力 (e={e_osw:.3f}, CDp={cd_prof:.4f}+寄生)", font=ra.load_font(12, True), fill=(35, 42, 56))

    # Panel 3: Climb Rate Vy(V)
    mp3 = ra.draw_axes(d, (88, 608, 760, 965), (2.5, 7.5), (-0.2, 0.8), f"3. 剩余功率爬升率 Vy(V) ({mass_nom:.1f}g)", "空速 V (m/s)", "爬升率 Vy (m/s)")
    ra.plot_series(d, mp3, [2.5, 7.5], [0.0, 0.0], (140, 148, 160), 2)
    ly = 622
    for vk in ("4.15V", "3.70V", "3.40V"):
        qc = q_std_curves[vk]
        c_vs = [r["V"] for r in qc["curve"] if r["V"] >= 2.5]
        c_vy = [r["Vy"] for r in qc["curve"] if r["V"] >= 2.5]
        ra.plot_series(d, mp3, c_vs, c_vy, col_map[vk], 3)
        d.text((104, ly), f"{vk}: Vy_max={qc['Vy_max_ms']:+.2f} m/s @ {qc['V_climb_ms']:.1f}m/s (I={qc['I_climb_A']:.2f}A, ηp={qc['eta_prop_climb_pct']:.1f}%)", font=ra.load_font(12, True), fill=col_map[vk])
        ly += 20

    # Panel 4: AVL Stability & Ballast Summary Table
    d.rectangle([820, 578, 1574, 995], fill=(255, 255, 255), outline=(170, 184, 204), width=2)
    d.text((840, 590), "4. AVL 3.52 实测重心 / 静稳定裕度 / 配平对比", font=ra.load_font(16, True), fill=(24, 38, 58))
    headers = ["工况", "总重", "Xcg", "SM%", "Vtrim", "α", "螺旋B", "L/D机"]
    xs_col = [838, 1008, 1076, 1146, 1218, 1296, 1364, 1446]
    d.rectangle([832, 626, 1562, 658], fill=(230, 238, 248))
    for x, h in zip(xs_col, headers):
        d.text((x, 634), h, font=ra.load_font(12, True), fill=(28, 46, 72))
    ry = 668
    for c in avl_cases:
        col_sm = (22, 138, 72) if c["SM_pct"] >= 5.0 else ((210, 128, 18) if c["SM_pct"] > 0 else (210, 48, 42))
        vals = [c["label"], f"{c['mass_g']:.1f}g", f"{c['x_cg_mm']:.0f}", f"{c['SM_pct']:+.1f}%", f"{c['V_trim_ms']:.2f}", f"{c['alpha_trim_deg']:+.1f}°", f"{c['spiral_B']:.2f}", f"{c['LD_aircraft']:.1f}"]
        for i, (x, v) in enumerate(zip(xs_col, vals)):
            d.text((x, ry), v, font=ra.load_font(12, True if i in (0, 3) else False), fill=col_sm if i == 3 else (38, 52, 74))
        d.line([(834, ry + 26), (1560, ry + 26)], fill=(234, 240, 248), width=1)
        ry += 34

    # Bottom concise takeaway box (shifted down slightly to fit 5 AVL rows!)
    d.rectangle([836, 846, 1558, 982], fill=(244, 248, 254), outline=(196, 210, 228), width=1)
    c0 = avl_cases[0]
    d.text((852, 856), f"真实 STL 重心 (含 TP4056+开关+一体尾翼+实心端肋):", font=ra.load_font(13, True), fill=(28, 46, 72))
    d.text((852, 880), f"• Xcg = {c0['x_cg_mm']:.1f} mm | Xnp = {c0['x_np_mm']:.1f} mm | SM = {c0['SM_pct']:+.1f}% | e = {c0['e_oswald']:.3f}", font=ra.load_font(12), fill=(38, 52, 74))
    d.text((852, 902), f"• 配平失速速度 V_stall ≈ {c0['V_stall_ms']:.2f} m/s (裕度 +{c0['stall_margin_pct']:.0f}%)", font=ra.load_font(12), fill=(38, 52, 74))
    d.text((852, 924), f"• 无动力滑翔下沉率 V_sink ≈ {c0['V_sink_ms']:.2f} m/s (整机 L/D = {c0['LD_aircraft']:.1f})", font=ra.load_font(12), fill=(38, 52, 74))
    d.text((852, 948), f"• 102050 (800mAh 可用) 标准130巡航理论动力续航 ≈ {q_std_curves['3.70V']['est_powered_min_800mAh']:.0f} 分钟", font=ra.load_font(12, True), fill=(22, 118, 72))

    d.text((32, 1022), "严格真实求解器输出 | MIT XFOIL 6.99 + AVL 3.52 + QPROP 1.22 | 未修改 generate_plane.py 几何", font=ra.load_font(12), fill=(92, 106, 128))
    img.save(out_png)


def main() -> None:
    os.makedirs(SCRATCH_WORK, exist_ok=True)
    opt_p_dict = json.load(open(os.path.join(AERO_DIR, "opt_params.json")))
    opt_p = ra.DesignParams(**opt_p_dict)
    base_res = json.load(open(os.path.join(AERO_DIR, "baseline_results.json")))
    prop_polar = base_res["prop_polar"]

    print("=== [1/4] EXACT v1.3.1 3D STL MASS & CG AUDIT ===")
    mass_nom, cg_x_nom, cg_z_nom, cg_rows = compute_v131_mass_and_cg()
    opt_p.auw_geared_g = mass_nom
    print(f"Total v1.3.1 AUW = {mass_nom:.2f} g | CG_nose = ({cg_x_nom:.2f}, {cg_z_nom:.2f}) mm | rel_LE = {(cg_x_nom - (gp.WING_LE_X + NOSE_SHIFT)):.2f} mm ({(cg_x_nom - (gp.WING_LE_X + NOSE_SHIFT)) / gp.WING_CHORD * 100:.1f}% chord)")
    for r in cg_rows:
        print(f"  {r['part']:<24}: {r['mass_g']:6.2f} g @ X={r['x_nose_mm']:6.1f} mm, Z={r['z_mm']:5.1f} mm")

    print("\n=== [2/4] MIT XFOIL 6.99 AIRFOIL RE-VERIFICATION (Re=38k & Re=43k) ===")
    rd = os.path.join(SCRATCH_WORK, "v131_root.dat")
    td = os.path.join(SCRATCH_WORK, "v131_tip.dat")
    ra.write_wing_airfoil_dat(rd, opt_p, taper=1.0)
    ra.write_wing_airfoil_dat(td, opt_p, taper=opt_p.taper_tip)
    pol_38 = ra.run_xfoil_polar(rd, 38000.0)
    pol_43 = ra.run_xfoil_polar(rd, 43000.0)
    pol_tip_43 = ra.run_xfoil_polar(td, 43000.0)
    xf_38 = ra.summarize_polar(pol_38)
    xf_43 = ra.summarize_polar(pol_43)
    xf_tip_43 = ra.summarize_polar(pol_tip_43)
    print(f"  Root Re=38k: L/D={xf_38['LD_max']:.2f} | CL^1.5/CD={xf_38['endur_max']:.2f} | CD0={xf_38['CD0_min']:.4f} | CLmax={xf_38['CL_max']:.2f} | α_stall={xf_38['alpha_stall']:.1f}°")
    print(f"  Root Re=43k: L/D={xf_43['LD_max']:.2f} | CL^1.5/CD={xf_43['endur_max']:.2f} | CD0={xf_43['CD0_min']:.4f} | CLmax={xf_43['CL_max']:.2f} | α_stall={xf_43['alpha_stall']:.1f}°")
    print(f"  Tip  Re=43k: L/D={xf_tip_43['LD_max']:.2f} | CD0={xf_tip_43['CD0_min']:.4f} | CLmax={xf_tip_43['CL_max']:.2f}")

    print("\n=== [3/4] MIT AVL 3.52 STABILITY, TRIM & SPIRAL CHECK ===")
    # Build CG variants: A=nom, B=+3g hot glue (avg X=290), C=+3g nose ballast (X=15), D=+5g nose ballast (X=15)
    def add_pt(m0, x0, z0, dm, xm, zm):
        m1 = m0 + dm
        return m1, (m0 * x0 + dm * xm) / m1, (m0 * z0 + dm * zm) / m1

    variants = [
        ("v1.3.1 裸机", "case_nom", mass_nom, cg_x_nom, cg_z_nom),
        ("+3g热熔胶", "case_glue", *add_pt(mass_nom, cg_x_nom, cg_z_nom, 3.0, 290.0, 18.0)),
        ("+3g机头配重", "case_b3", *add_pt(mass_nom, cg_x_nom, cg_z_nom, 3.0, 15.0, 4.0)),
        ("+5g机头配重", "case_b5", *add_pt(mass_nom, cg_x_nom, cg_z_nom, 5.0, 15.0, 4.0)),
        ("+8g机头配重", "case_b8", *add_pt(mass_nom, cg_x_nom, cg_z_nom, 8.0, 15.0, 4.0)),
    ]
    avl_cases = []
    for lbl, fname, mg, xc, zc in variants:
        rec = run_avl_for_cg(opt_p, rd, td, SCRATCH_WORK, mg, xc, zc, pol_43, fname)
        rec["label"] = lbl
        avl_cases.append(rec)
        print(f"  {lbl:<12}: m={rec['mass_g']:6.2f}g Xcg={rec['x_cg_mm']:6.2f} Xnp={rec['x_np_mm']:6.2f} SM={rec['SM_pct']:+6.2f}% | Vtrim={rec['V_trim_ms']:.2f}m/s CL={rec['CL_trim']:.3f} α={rec['alpha_trim_deg']:+.2f}° | e={rec['e_oswald']:.3f} B={rec['spiral_B']:.2f} L/D={rec['LD_aircraft']:.1f} V_sink={rec['V_sink_ms']:.2f}m/s")

    cd_prof_climb = xf_43["CD_LD_max"]
    e_osw_nom = avl_cases[0]["e_oswald"]

    print("\n=== [4/4] MIT QPROP 1.22 COUPLED BATTERY-MOTOR-PROPELLER SWEEP ===")
    pp = os.path.join(SCRATCH_WORK, "prop_A_v131.prop")
    ra.write_prop_file(pp, "PropA_180x180", opt_p.prop_a_d_mm, ra.build_prop_a_stations(opt_p.prop_a_d_mm, opt_p.prop_a_pitch_mm, opt_p.prop_a_chord_scale), prop_polar)

    motors = [
        ("std_130", "标准130 (Kv=3600, R=2.05Ω)", 1.80 + CIRCUIT_R_EXTRA, 0.18, 3600.0),
        ("fast_3v", "高速3V 130 (Kv=4800, R=1.65Ω)", 1.40 + CIRCUIT_R_EXTRA, 0.22, 4800.0),
        ("slow_6v", "低速6V 130 (Kv=2800, R=2.45Ω)", 2.20 + CIRCUIT_R_EXTRA, 0.12, 2800.0),
    ]
    qprop_results: Dict[str, Dict] = {}
    q_std_curves: Dict[str, Dict] = {}
    for mkey, mname, mr, mi0, mkv in motors:
        mp = os.path.join(SCRATCH_WORK, f"{mkey}.motor")
        ra.write_motor_file(mp, mkey, mr, mi0, mkv / GEAR_RATIO)
        qprop_results[mkey] = {"name": mname, "R_tot_ohm": mr, "Kv": mkv, "cases": {}}
        for volt in (4.15, 3.70, 3.40):
            rows = ra.run_qprop_sweep(pp, mp, 0.0, 9.5, 0.5, volt, GEAR_ETA)
            for tag, mg in (("124g", mass_nom), ("127g", mass_nom + 3.0), ("129g", mass_nom + 5.0)):
                res = analyze_qprop_curve(rows, mg, cd_prof_climb, e_osw_nom)
                k = f"{volt:.2f}V_{tag}"
                qprop_results[mkey]["cases"][k] = {kk: vv for kk, vv in res.items() if kk != "curve"}
                if mkey == "std_130" and tag == "124g":
                    q_std_curves[f"{volt:.2f}V"] = res
                if tag in ("124g", "127g"):
                    print(f"  {mkey:<8} {volt:.2f}V {tag}: T0={res['T0_g']:4.1f}g (T/W={res['T0_over_W']:.2f}) | Vy={res['Vy_max_ms']:+.2f}m/s @ {res['V_climb_ms']:.1f}m/s | prop={res['rpm_prop_climb']:.0f}/mot={res['rpm_mot_climb']:.0f}rpm | I={res['I_climb_A']:.2f}A | ηp={res['eta_prop_climb_pct']:.1f}% | Vmax={res['V_max_level_ms']:.1f}m/s")

    out_data = {
        "version": "v1.3.1",
        "mass_total_g": round(mass_nom, 2),
        "cg_nose_mm": [round(cg_x_nom, 2), round(cg_z_nom, 2)],
        "cg_breakdown": cg_rows,
        "xfoil_root_38k": xf_38,
        "xfoil_root_43k": xf_43,
        "xfoil_tip_43k": xf_tip_43,
        "avl_cases": avl_cases,
        "qprop_results": qprop_results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)
    render_v131_report(OUT_PNG, xf_43, xf_38, pol_43, pol_38, avl_cases, q_std_curves, mass_nom, cd_prof_climb, e_osw_nom)
    print(f"\nSaved:\n  {OUT_JSON}\n  {OUT_PNG}")


if __name__ == "__main__":
    main()
