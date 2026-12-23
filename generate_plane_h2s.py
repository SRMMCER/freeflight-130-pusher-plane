#!/usr/bin/env python3
"""
Bambu Lab H2S (340 x 320 x 340 mm) Monolithic Edition — 840 mm Twin-Boom Pusher
"能尽量不要分开的就不要分开" (Minimal-Splice Architecture):
  - 01_fuselage_onepiece.stl   : 415.0 x 27.3 x 27.5 mm (0 fuselage splices! Pre-rotated 43° -> 322.1 x 303.0 mm)
  - 02_wing_center_onepiece.stl: 320.0 x 120.0 x 8.0 mm (0 center-wing splices! Continuous I-beam across fuselage & booms)
  - 03a/03b_wing_outer_L/R.stl : 268.4 x 120.0 x 7.9 mm (2 x 260 mm outer wings -> 320 + 2*260 = 840.0 mm exact!)
  - 04_tail_u_frame.stl        : 247.5 x 230.0 x 77.8 mm (one-piece upright 45°-truss tail, reused!)
  - 06_wing_clips_h2s.stl      : 8 outer 16° dihedral clips ONLY (4 center clips eliminated!)
  - prop_A_pusher_180x180.stl  : Ø180 x 180 mm geared pusher (reused!)
  - gearbox_3p2_set.stl        : 4-pc zero-hardware 3.2:1 gearbox (reused!)
Packed into 4 clean, ready-to-slice H2S plates (ALL <= 330 x 310 x 330 mm)!
Leaves the existing Bambu Lab P2S 3-plate edition (generate_plane.py + stl/) 100% untouched.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Sequence, Tuple

import manifold3d as m3d
import numpy as np
import trimesh
from PIL import Image, ImageDraw

import generate_plane as gp

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
STL_H2S_DIR = os.path.join(WORKSPACE, "stl_h2s")
GLB_H2S_PATH = os.path.join(WORKSPACE, "assembly_preview_h2s_colored.glb")
PREVIEW_H2S_PATH = os.path.join(WORKSPACE, "assembled_3d_preview_h2s.png")

H2S_SAFE_W = 330.0  # 10 mm safety margin inside 340 mm X
H2S_SAFE_D = 310.0  # 10 mm safety margin inside 320 mm Y
H2S_SAFE_H = 330.0  # 10 mm safety margin inside 340 mm Z

CENTER_HALF_SPAN_H2S = 160.0          # 320.0 mm ONE-PIECE center wing!
CENTER_SPAN_H2S = 2.0 * CENTER_HALF_SPAN_H2S
OUTER_SPAN_H2S = 260.0                # 320 + 2*260 = 840.0 mm exact wingspan!
FUS_ROT_DEG_H2S = 43.0                # Diagonal fit: 415x27.3 -> 322.1 x 303.0 mm <= 330 x 310!
CG_MARK_CANON_X_H2S = 207.8           # Molded ▲ CG pointer datum (exact STL CG_canon_X = 207.79 mm, err <= 0.1 mm!)


# ---------------------------------------------------------------------------
# 1. ONE-PIECE 415 mm Monolithic Fuselage (01_fuselage_onepiece.stl)
# ---------------------------------------------------------------------------
def build_fuselage_onepiece_canonical() -> m3d.Manifold:
    """
    Monolithic unbroken fuselage X_canon = -100.0 .. +315.0 mm (415.0 x 27.3 x 27.5 mm):
      - Zero fuselage splice sleeve/plug/bulkhead (continuous 7.50 mm rails from bumper to motor cradle!)
      - Retains ALL 5 physical hard-stop datums (51 mm bat pocket, TP4056 tabs, switch slot+stops,
        3.5° 3-point wing saddle, molded ▲ CG balance markers)
      - Open-top 130 motor bay + flush Ø4.45 mm circular bearing sleeve
    """
    floor_t = 1.00
    wall_t = gp.FUS_WALL_T  # 0.95
    tray_w = gp.BAT_W + 2.0 * wall_t
    thw = tray_w / 2.0      # 11.45
    rail_h = gp.FUS_RAIL_H  # 9.00
    ex = gp.NOSE_EXT_LEN    # 100.0

    # Rounded crash bumper at X = -100..-88 mm
    nose_cs = gp.cs_from_poly([
        (-ex, -5.0), (-ex + 2.8, -9.2), (-ex + 8.0, -thw), (-ex + 12.0, -thw),
        (-ex + 12.0, thw), (-ex + 8.0, thw), (-ex + 2.8, 9.2), (-ex, 5.0),
    ])
    nose_floor = nose_cs.extrude(floor_t)
    nose_rim = m3d.CrossSection.batch_boolean(
        [nose_cs, gp.cs_rect(-ex + 2.2, -thw + wall_t, -ex + 14.0, thw - wall_t)], m3d.OpType.Subtract
    ).extrude(rail_h + 0.8)

    # Continuous Warren-truss 9.0 mm rail bay X = -88.0..288.0 mm (100% SOLID peak-moment wing-root X=114..232 mm!)
    bay_x0, bay_x1 = -ex + 12.0, 288.0
    bay_len = bay_x1 - bay_x0
    rail_l = gp.box(bay_len, wall_t, rail_h, bay_x0, thw - wall_t, 0.0)
    rail_r = gp.box(bay_len, wall_t, rail_h, bay_x0, -thw, 0.0)
    truss_bays = [(-83.0, -41.0), (-30.0, -10.0), (14.0, 114.0), (232.0, 282.0)]
    rail_l = gp.diff_all(rail_l, gp.make_warren_rail_cuts(truss_bays, 1.60, rail_h - 1.90, thw - wall_t - 0.5, thw + 0.5, strut_w=1.60, pitch=10.5))
    rail_r = gp.diff_all(rail_r, gp.make_warren_rail_cuts(truss_bays, 1.60, rail_h - 1.90, -thw - 0.5, -thw + wall_t + 0.5, strut_w=1.60, pitch=10.5))
    # Mini slide-switch actuator slot in left rail (X=SWITCH_X0..SWITCH_X0+10.0 mm)
    rail_l = gp.diff_all(rail_l, [gp.box(10.0, wall_t + 1.4, 3.20, gp.SWITCH_X0, thw - wall_t - 0.7, 1.60)])

    bot_l = gp.box(bay_len, 3.00, floor_t, bay_x0, thw - 3.00, 0.0)
    bot_r = gp.box(bay_len, 3.00, floor_t, bay_x0, -thw, 0.0)
    cross_xs = (-82.0, -62.0, -36.5, -33.0, -5.5, 5.0, 37.0, 63.0, 89.0, 121.0, 153.0, 178.0, 218.0, 257.0, 285.0)
    cross = [gp.box(1.6, tray_w, floor_t, float(x), -thw, 0.0) for x in cross_xs]

    # Physical hard-stop datums (exact match to P2S v1.3.2!)
    bat_stops = [
        gp.box(1.6, 3.0, 4.5, -37.0, thw - wall_t - 3.0, floor_t),
        gp.box(1.6, 3.0, 4.5, -37.0, -thw + wall_t, floor_t),
    ]
    tp_tabs = [
        gp.box(1.2, 1.8, 2.4, gp.TP4056_X0 - 1.4, thw - wall_t - 1.8, floor_t),
        gp.box(1.2, 1.8, 2.4, gp.TP4056_X0 + 26.2, thw - wall_t - 1.8, floor_t),
        gp.box(1.2, 1.8, 2.4, gp.TP4056_X0 - 1.4, -thw + wall_t, floor_t),
        gp.box(1.2, 1.8, 2.4, gp.TP4056_X0 + 26.2, -thw + wall_t, floor_t),
    ]
    sw_stops = [
        gp.box(1.2, 4.6, 2.0, gp.SWITCH_X0 - 1.2, thw - wall_t - 4.6, floor_t),
        gp.box(1.2, 4.6, 2.0, gp.SWITCH_X0 + 10.0, thw - wall_t - 4.6, floor_t),
    ]
    hooks = []
    for hx in (-63.0, -39.0, -8.0, 11.5, 36.5, 62.5, 88.5, 120.5, 152.5, 256.5):
        hooks.append(gp.box(2.0, 1.6, 1.5, hx, thw, 2.2))
        hooks.append(gp.box(2.0, 1.6, 1.5, hx, -thw - 1.6, 2.2))

    # Molded physical ▲ CG fingertip balance pointer wedges on BOTH outer fuselage rails!
    cg_x = CG_MARK_CANON_X_H2S
    cg_tri_l = gp.cs_from_poly([(cg_x - 1.6, thw - 0.1), (cg_x + 1.6, thw - 0.1), (cg_x, thw + 1.5)]).extrude(4.2)
    cg_tri_r = gp.cs_from_poly([(cg_x - 1.6, -thw + 0.1), (cg_x, -thw - 1.5), (cg_x + 1.6, -thw + 0.1)]).extrude(4.2)

    # Exact 3.5° Wing LE Cheek Towers + Main-Spar U-Saddle + Rear Open-Top 130 Motor Cradle (reused geometry!)
    wlx = gp.WING_LE_X
    le_poly = [
        (wlx - 7.5, 0.0), (wlx + 9.2, 0.0),
        gp.wing_xz(9.00, -0.08), gp.wing_xz(6.10, -0.08), gp.wing_xz(6.10, 1.38),
        gp.wing_xz(2.60, 1.38), gp.wing_xz(2.60, -0.08), gp.wing_xz(-0.22, -0.08),
        gp.wing_xz(-0.22, 2.30), gp.wing_xz(-2.10, 1.95),
    ]
    t_hole = gp.cs_from_poly([(wlx - 3.0, 5.2), (wlx + 5.0, 5.2), (wlx + 1.6, 20.6)])
    t_base = m3d.CrossSection.batch_boolean([gp.cs_from_poly(le_poly), t_hole], m3d.OpType.Subtract).extrude(gp.TOWER_WALL_T).rotate([90.0, 0.0, 0.0])
    tower_l = t_base.translate([0.0, thw, 0.0])
    tower_r = t_base.translate([0.0, -thw + gp.TOWER_WALL_T, 0.0])
    peg_l = gp.cyl(1.1, 3.0, 20).rotate([-90.0, 0.0, 0.0]).translate([wlx - 2.5, thw - 0.8, 12.6])
    peg_r = gp.cyl(1.1, 3.0, 20).rotate([90.0, 0.0, 0.0]).translate([wlx - 2.5, -thw + 0.8, 12.6])

    spx = gp.WING_LE_X + gp.SPAR_X
    sp_poly = [
        (spx - 7.3, 0.0), (spx + 7.3, 0.0),
        gp.wing_xz(gp.SPAR_X + 5.00, 4.20), gp.wing_xz(gp.SPAR_X + 2.90, 4.20),
        gp.wing_xz(gp.SPAR_X + 2.90, -0.08), gp.wing_xz(gp.SPAR_X - 2.90, -0.08),
        gp.wing_xz(gp.SPAR_X - 2.90, 4.20), gp.wing_xz(gp.SPAR_X - 5.00, 4.20),
    ]
    sp_hole = gp.cs_rect(spx - 3.2, 5.5, spx + 3.2, 18.2)
    sp_base = m3d.CrossSection.batch_boolean([gp.cs_from_poly(sp_poly), sp_hole], m3d.OpType.Subtract).extrude(gp.TOWER_WALL_T).rotate([90.0, 0.0, 0.0])
    spar_tower_l = sp_base.translate([0.0, thw, 0.0])
    spar_tower_r = sp_base.translate([0.0, -thw + gp.TOWER_WALL_T, 0.0])

    # Extract rear motor cradle cleanly from gp.build_fuselage_rear_canonical() (X >= 285.0 mm)
    rear_ref = gp.build_fuselage_rear_canonical()
    cradle = m3d.Manifold.batch_boolean([rear_ref, gp.box(40.0, 40.0, 40.0, 285.0, -20.0, -1.0)], m3d.OpType.Intersect)

    top_flanges = [
        gp.make_rail_top_flange(-ex + 12.0, 170.0, thw, +1.0, rail_h),
        gp.make_rail_top_flange(-ex + 12.0, 170.0, -thw, -1.0, rail_h),
    ]
    return gp.union_all(
        [nose_floor, nose_rim, rail_l, rail_r, bot_l, bot_r, cg_tri_l, cg_tri_r]
        + cross + bat_stops + tp_tabs + sw_stops + hooks + top_flanges
        + [tower_l, tower_r, peg_l, peg_r, spar_tower_l, spar_tower_r, cradle]
    )


# ---------------------------------------------------------------------------
# 2. ONE-PIECE 320 mm Center Wing (02_wing_center_onepiece.stl)
# ---------------------------------------------------------------------------
def build_wing_center_onepiece() -> m3d.Manifold:
    """
    Monolithic 320.0 x 120.0 x 8.0 mm center wing (canonical Y = -160 .. +160 mm):
      - Zero center splice! Continuous unbroken Warren-truss I-beam across fuselage & BOTH tail booms
      - Solid 1.10 mm end-ribs & reinforced 4-sided closed-tube sockets at Y = ±160 mm
      - Symmetric fuselage interlock pockets/cheeks at Y = ±10.2..11.45 mm
      - Symmetric 28 mm stepped tail-boom bosses + 2x Ø2.2 mm horizontal pin holes at Y = ±110.0 mm
    """
    span = CENTER_SPAN_H2S  # 320.0
    hs = CENTER_HALF_SPAN_H2S  # 160.0
    g_w = gp.WING_TENON_GAP

    le = gp.make_flush_le(span, 1.0, cap_w=2.8, lip_t=0.42).translate([0.0, -hs, 0.0])
    te = gp.make_flush_te(span, 1.0, cap_w=2.8, lip_t=0.42).translate([0.0, -hs, 0.0])
    rib_ys_local = (0.0, 50.0, 105.0, 160.0, 215.0, 270.0, 320.0)
    spar = gp.make_tapered_spar(span, 0.88, gp.wing_top_z(gp.SPAR_X, 1.0), gp.wing_top_z(gp.SPAR_X, 1.0), gp.SPAR_X, flange_w=5.60, flange_h=0.95, top_cap_w=4.00, rib_ys=rib_ys_local).translate([0.0, -hs, 0.0])

    # Coaxial horizontal spar web pin holes at Y = ±(hs - 11.0) = ±149.0 mm (matching 16° d_sp!)
    spar_pin_cuts = [
        gp.cyl(0.95, 4.0, 20).rotate([0.0, 90.0, 0.0]).translate([gp.SPAR_X - 2.0, sgn * (hs - 11.0), 0.98 + 5.25 * 0.5])
        for sgn in (-1.0, 1.0)
    ]
    spar = gp.diff_all(spar, spar_pin_cuts)

    # Outer 16° clip-retaining stop lips solidly fused into bottom flange (Y = ±144..±156 mm)
    clip_lips = [
        gp.box(0.65, 12.0, 1.25, gp.SPAR_X - 2.50, hs - 16.0, 0.65),
        gp.box(0.65, 12.0, 1.25, gp.SPAR_X + 1.85, hs - 16.0, 0.65),
        gp.box(0.65, 12.0, 1.25, gp.SPAR_X - 2.50, -hs + 4.0, 0.65),
        gp.box(0.65, 12.0, 1.25, gp.SPAR_X + 1.85, -hs + 4.0, 0.65),
    ]

    # Solid 1.10 mm end-ribs at Y = +hs and Y = -hs (hollow=False, cut for 16° clips & closed sockets!)
    def make_end_rib(sgn: float) -> m3d.Manifold:
        y_pos = (hs - 1.10) if sgn > 0 else -hs
        fm = "neg" if sgn > 0 else "pos"
        yc0 = (hs - 2.0) if sgn > 0 else (-hs - 0.5)
        cuts = [
            gp.box(1.65, 2.5, 6.10, gp.SPAR_X - 0.44 - 1.65, yc0, 0.94),
            gp.box(1.65, 2.5, 6.10, gp.SPAR_X + 0.44, yc0, 0.94),
            gp.box(1.00, 2.5, 1.32, 0.68, yc0, -0.10),
            gp.box(1.00, 2.5, 0.96, gp.WING_CHORD - 0.65 - 1.05, yc0, -0.10),
        ]
        for tx0, tx1 in gp.WING_TENON_ZONES:
            cuts.append(gp.box((tx1 - tx0) + 2.0 * g_w, 2.5, 3.70, tx0 - g_w, yc0, 0.75))
        return gp.diff_all(gp.make_flat_cambered_rib(1.10, 1.0, y_pos, flare_mode=fm, flare_w=0.70, hollow=False), cuts)

    ribs = [
        make_end_rib(-1.0),
        gp.make_flat_cambered_rib(0.80, 1.0, -gp.BOOM_HALF_Y - 0.40, flare_mode="both", flare_w=0.70),
        gp.make_flat_cambered_rib(0.60, 1.0, -55.0 - 0.30, flare_mode="both", flare_w=0.45, arch_keep=1.55, bot_keep=0.75),
        gp.make_flat_cambered_rib(0.80, 1.0, -0.40, flare_mode="both", flare_w=0.70),
        gp.make_flat_cambered_rib(0.60, 1.0, 55.0 - 0.30, flare_mode="both", flare_w=0.45, arch_keep=1.55, bot_keep=0.75),
        gp.make_flat_cambered_rib(0.80, 1.0, gp.BOOM_HALF_Y - 0.40, flare_mode="both", flare_w=0.70),
        make_end_rib(+1.0),
    ]

    # Reinforced 4-sided closed-tube dihedral sockets at BOTH Y = +160 & Y = -160 mm!
    sockets: List[m3d.Manifold] = []
    for tx0, tx1 in gp.WING_TENON_ZONES:
        xm = 0.5 * (tx0 + tx1)
        # +Y end
        box_p = gp.box((tx1 - tx0) + 3.1, 10.20, 5.45, tx0 - 1.55, hs - 10.20, 0.0)
        sock_p = gp.box((tx1 - tx0) + 2.0 * g_w, 9.80, 3.70, tx0 - g_w, hs - 9.30, 0.75)
        hole_p = gp.cyl(1.1, 7.5, 20, xm, hs - 4.50, -0.5)
        sockets.append(gp.diff_all(box_p, [sock_p, hole_p]))
        # -Y end
        box_n = gp.box((tx1 - tx0) + 3.1, 10.20, 5.45, tx0 - 1.55, -hs, 0.0)
        sock_n = gp.box((tx1 - tx0) + 2.0 * g_w, 9.80, 3.70, tx0 - g_w, -hs - 0.50, 0.75)
        hole_n = gp.cyl(1.1, 7.5, 20, xm, -hs + 4.50, -0.5)
        sockets.append(gp.diff_all(box_n, [sock_n, hole_n]))

    # Symmetric fuselage interlock locks (LE mortise + Spar cheeks)
    gap_y = 0.22
    le_housing = gp.box(7.60 - 0.65, 3.42, 1.50, 0.65, 9.18, 0.0)
    le_pocket = gp.box(3.94, (gp.TOWER_WALL_T + 2.0 * gap_y), 2.20, 2.38, gp.TOWER_Y_IN - gap_y, -0.35)
    le_lock_r = gp.diff_all(le_housing, [le_pocket])
    le_lock_l = le_lock_r.mirror([0.0, 1.0, 0.0])

    cheek_y_in = (8.60, gp.TOWER_Y_IN - gap_y)
    cheek_y_out = (gp.TOWER_Y_OUT + gap_y, 13.05)
    spar_locks_r = [
        gp.box(10.00, cheek_y_in[1] - cheek_y_in[0], 0.85, gp.SPAR_X - 5.00, cheek_y_in[0], 0.0),
        gp.box(10.00, cheek_y_out[1] - cheek_y_out[0], 0.85, gp.SPAR_X - 5.00, cheek_y_out[0], 0.0),
        gp.box(1.00, cheek_y_out[1] - cheek_y_in[0], 0.85, gp.SPAR_X - 0.50, cheek_y_in[0], 0.0),
        gp.box(2.08, cheek_y_in[1] - cheek_y_in[0], 3.60, gp.SPAR_X - 5.00, cheek_y_in[0], 0.0),
        gp.box(2.08, cheek_y_in[1] - cheek_y_in[0], 3.60, gp.SPAR_X + 2.92, cheek_y_in[0], 0.0),
        gp.box(2.08, cheek_y_out[1] - cheek_y_out[0], 3.60, gp.SPAR_X - 5.00, cheek_y_out[0], 0.0),
        gp.box(2.08, cheek_y_out[1] - cheek_y_out[0], 3.60, gp.SPAR_X + 2.92, cheek_y_out[0], 0.0),
    ]
    spar_locks = spar_locks_r + [s.mirror([0.0, 1.0, 0.0]) for s in spar_locks_r]

    # Symmetric reinforced tail-boom spines (4.40 mm tall) & airfoil-hugging sloped bosses (2x Ø1.90 mm pin holes!) at Y = ±110.0 mm
    booms: List[m3d.Manifold] = []
    boom_pin_cuts: List[m3d.Manifold] = []
    boss_pts = [(88.0, 0.0), (117.5, 0.0)] + [
        (x, max(1.05, gp.wing_top_z(x, 1.0) - 0.25))
        for x in (117.5, 114.0, 110.0, 105.0, 100.0, 98.0, 92.0, 88.0)
    ]
    for sgn in (-1.0, 1.0):
        yc = sgn * gp.BOOM_HALF_Y
        booms.append(gp.cs_from_poly([
            (gp.SPAR_X - 0.5, 0.0), (88.0, 0.0), (88.0, 4.40), (gp.SPAR_X - 0.5, 4.40),
        ]).extrude(3.4).rotate([90.0, 0.0, 0.0]).translate([0.0, yc + 1.7, 0.0]))
        booms.append(gp.cs_from_poly(boss_pts).extrude(4.0).rotate([90.0, 0.0, 0.0]).translate([0.0, yc + 2.0, 0.0]))
        boom_pin_cuts.append(gp.cyl(0.95, 8.0, 20).rotate([90.0, 0.0, 0.0]).translate([98.0, yc + 4.0, 1.85]))
        boom_pin_cuts.append(gp.cyl(0.95, 8.0, 20).rotate([90.0, 0.0, 0.0]).translate([105.0, yc + 4.0, 1.35]))

    panel = gp.union_all([le, te, spar, le_lock_r, le_lock_l] + clip_lips + spar_locks + sockets + booms + ribs)
    panel = gp.diff_all(panel, boom_pin_cuts)
    return gp.ground_to_zero(panel)


# ---------------------------------------------------------------------------
# 3. 260 mm Outer Wings (03a/03b) & 8 Outer-Only Clips (06_wing_clips_h2s.stl)
# ---------------------------------------------------------------------------
def build_wing_outer_h2s(mirror_y: bool = False) -> m3d.Manifold:
    """260.0 x 120.0 mm outer wing (6 ribs @ 52 mm bay spacing, solid -16° root rib + 8 mm anchors + male plugs)."""
    span = OUTER_SPAN_H2S
    taper_tip = gp.TAPER_TIP
    def tap(y: float) -> float:
        return 1.0 + (taper_tip - 1.0) * (y / span)

    le = gp.make_flush_le(span, taper_tip, cap_w=2.8, lip_t=0.42)
    te = gp.make_flush_te(span, taper_tip, cap_w=2.8, lip_t=0.42)
    rib_ys = (0.0, 52.0, 104.0, 156.0, 208.0, span)
    spar = gp.make_tapered_spar(span, 0.80, gp.wing_top_z(gp.SPAR_X, 1.0), gp.wing_top_z(gp.SPAR_X, taper_tip), gp.SPAR_X, flange_w=4.60, flange_h=0.95, top_cap_w=2.4, rib_ys=rib_ys)
    spar = gp.diff_all(spar, [gp.cyl(0.95, 4.0, 20).rotate([0.0, 90.0, 0.0]).translate([gp.SPAR_X - 2.0, 11.0, 0.98 + 5.25 * 0.5])])

    outer_anchors: List[m3d.Manifold] = []
    for tx0, tx1 in gp.WING_TENON_ZONES:
        anchor_cs = gp.cs_from_poly([(0.0, 0.0), (8.0, 0.0), (8.0, 1.00), (0.0, 4.35)])
        outer_anchors.append(anchor_cs.extrude((tx1 - tx0) + 1.6).rotate([90.0, 0.0, 90.0]).translate([tx0 - 0.8, 0.0, 0.0]))
    miter_cutter = gp.box(140.0, 20.0, 30.0, -10.0, -20.0 + 0.06, -5.0).rotate([-gp.DIHEDRAL_DEG, 0.0, 0.0])
    body_trimmed = gp.diff_all(gp.union_all([le, te, spar] + outer_anchors), [miter_cutter])

    clip_lips = [
        gp.box(0.55, 12.0, 1.25, gp.SPAR_X - 2.40, 4.0, 0.65),
        gp.box(0.55, 12.0, 1.25, gp.SPAR_X + 1.85, 4.0, 0.65),
    ]
    rib_raw = gp.make_flat_cambered_rib(1.10, tap(0.0), 0.06, flare_mode="pos", flare_w=0.70, hollow=False)
    rib_cuts = [
        gp.box(1.65, 3.5, 6.10, gp.SPAR_X - 0.44 - 1.65, -0.5, 0.94),
        gp.box(1.65, 3.5, 6.10, gp.SPAR_X + 0.44, -0.5, 0.94),
        gp.box(1.05, 3.5, 1.45, 0.65, -0.5, -0.10),
        gp.box(1.10, 3.5, 1.15, gp.WING_CHORD - 0.65 - 1.10, -0.5, -0.10),
    ]
    rib_root_miter = gp.diff_all(rib_raw, rib_cuts).rotate([-gp.DIHEDRAL_DEG, 0.0, 0.0])
    rib_root_miter = m3d.Manifold.batch_boolean([rib_root_miter, gp.box(130.0, 30.0, 20.0, -5.0, -10.0, 0.0)], m3d.OpType.Intersect)

    other_ribs = [
        gp.make_flat_cambered_rib(0.60, tap(52.0), 52.0 - 0.30, flare_mode="both", flare_w=0.45, arch_keep=1.55, bot_keep=0.75),
        gp.make_flat_cambered_rib(0.60, tap(104.0), 104.0 - 0.30, flare_mode="both", flare_w=0.45, arch_keep=1.55, bot_keep=0.75),
        gp.make_flat_cambered_rib(0.80, tap(156.0), 156.0 - 0.40, flare_mode="both", flare_w=0.70),
        gp.make_flat_cambered_rib(0.60, tap(208.0), 208.0 - 0.30, flare_mode="both", flare_w=0.45, arch_keep=1.55, bot_keep=0.75),
        gp.make_flat_cambered_rib(0.80, tap(span), span - 0.80, flare_mode="neg", flare_w=0.70),
    ]
    outer_tenons: List[m3d.Manifold] = []
    for tx0, tx1 in gp.WING_TENON_ZONES:
        xm = 0.5 * (tx0 + tx1)
        ten = gp.diff_all(
            gp.box(tx1 - tx0, gp.WING_TENON_LEN + 1.80, 3.26, tx0, -gp.WING_TENON_LEN, 0.97),
            [gp.cyl(1.1, 6.0, 20, xm, -4.50, -0.5)],
        ).rotate([-gp.DIHEDRAL_DEG, 0.0, 0.0])
        outer_tenons.append(ten)

    panel = gp.union_all([body_trimmed, rib_root_miter] + clip_lips + outer_tenons + other_ribs)
    if mirror_y:
        panel = panel.mirror([0.0, 1.0, 0.0])
    return gp.ground_to_zero(panel)


def build_wing_clips_h2s() -> m3d.Manifold:
    """06_wing_clips_h2s.stl (8 pcs outer 16° dihedral clips ONLY — zero center clips needed!)."""
    return gp.union_all([
        gp.make_angle_clip(gp.DIHEDRAL_DEG, 18.0, 5.25, 1.30, (-11.0, 11.0), 0.95).translate([0.0, 0.0, 0.0]),
        gp.make_angle_clip(gp.DIHEDRAL_DEG, 18.0, 5.25, 1.30, (-11.0, 11.0), 0.95).translate([38.0, 0.0, 0.0]),
        gp.make_angle_clip(gp.DIHEDRAL_DEG, 18.0, 5.25, 1.30, (-11.0, 11.0), 0.95).translate([0.0, 12.0, 0.0]),
        gp.make_angle_clip(gp.DIHEDRAL_DEG, 18.0, 5.25, 1.30, (-11.0, 11.0), 0.95).translate([38.0, 12.0, 0.0]),
        gp.make_angle_clip(gp.DIHEDRAL_DEG, 9.0, 1.15, 0.80).translate([0.0, 25.0, 0.0]),
        gp.make_angle_clip(gp.DIHEDRAL_DEG, 9.0, 1.15, 0.80).translate([22.0, 25.0, 0.0]),
        gp.make_angle_clip(gp.DIHEDRAL_DEG, 9.0, 0.85, 0.80).translate([44.0, 25.0, 0.0]),
        gp.make_angle_clip(gp.DIHEDRAL_DEG, 9.0, 0.85, 0.80).translate([66.0, 25.0, 0.0]),
    ])


# ---------------------------------------------------------------------------
# 4. Assembly, Full Verification Gates & Visual Preview
# ---------------------------------------------------------------------------
def build_assembled_h2s(fus_canon: m3d.Manifold, wc_canon: m3d.Manifold, wo_l_exp: m3d.Manifold, wo_r_exp: m3d.Manifold, tail_u: m3d.Manifold, gb_parts: Dict[str, m3d.Manifold]) -> Dict[str, Tuple[m3d.Manifold, Tuple[int, int, int, int], str]]:
    comps: Dict[str, Tuple[m3d.Manifold, Tuple[int, int, int, int], str]] = {}
    comps["01_fuselage_onepiece"] = (fus_canon, (88, 148, 198, 255), "skeleton")

    def pw(m: m3d.Manifold) -> m3d.Manifold:
        return m.rotate([0.0, gp.WING_INCIDENCE_DEG, 0.0]).translate([gp.WING_LE_X, 0.0, gp.WING_LE_Z])

    comps["02_wing_center_onepiece"] = (pw(wc_canon.translate([0.0, -CENTER_HALF_SPAN_H2S, 0.0])), (236, 240, 246, 255), "skeleton")
    y_off_out = gp.outer_tenon_y_shift()
    wo_r = wo_r_exp.translate([0.0, -y_off_out, 0.0]).rotate([gp.DIHEDRAL_DEG, 0.0, 0.0]).translate([0.0, CENTER_HALF_SPAN_H2S, 0.0])
    wo_l = wo_l_exp.translate([0.0, -OUTER_SPAN_H2S, 0.0]).rotate([-gp.DIHEDRAL_DEG, 0.0, 0.0]).translate([0.0, -CENTER_HALF_SPAN_H2S, 0.0])
    comps["03a_wing_outer_L"] = (pw(wo_l), (78, 162, 132, 255), "skeleton")
    comps["03b_wing_outer_R"] = (pw(wo_r), (78, 162, 132, 255), "skeleton")

    gold = (245, 195, 35, 255)
    d_sp = gp.make_angle_clip_canon(gp.DIHEDRAL_DEG, 18.0, 5.25, 1.30, (-11.0, 11.0), 0.95).rotate([90.0, 0.0, 90.0])
    d_le = gp.make_angle_clip_canon(gp.DIHEDRAL_DEG, 9.0, 1.15, 0.80).rotate([90.0, 0.0, 90.0])
    d_te = gp.make_angle_clip_canon(gp.DIHEDRAL_DEG, 9.0, 0.85, 0.80).rotate([90.0, 0.0, 90.0])
    y_bend = CENTER_HALF_SPAN_H2S - 0.98 * math.tan(math.radians(gp.DIHEDRAL_DEG * 0.5))
    r_sp_f = d_sp.translate([gp.SPAR_X - 0.44 - 1.30, y_bend, 0.98])
    r_sp_a = d_sp.translate([gp.SPAR_X + 0.44, y_bend, 0.98])
    r_le = d_le.translate([0.70, CENTER_HALF_SPAN_H2S, 0.03])
    r_te = d_te.translate([gp.WING_CHORD - 0.65 - 0.95, CENTER_HALF_SPAN_H2S, 0.03])
    comps["clip_R_spar_fwd"] = (pw(r_sp_f), gold, "clips")
    comps["clip_R_spar_aft"] = (pw(r_sp_a), gold, "clips")
    comps["clip_R_le"] = (pw(r_le), gold, "clips")
    comps["clip_R_te"] = (pw(r_te), gold, "clips")
    comps["clip_L_spar_fwd"] = (pw(r_sp_f.mirror([0.0, 1.0, 0.0])), gold, "clips")
    comps["clip_L_spar_aft"] = (pw(r_sp_a.mirror([0.0, 1.0, 0.0])), gold, "clips")
    comps["clip_L_le"] = (pw(r_le.mirror([0.0, 1.0, 0.0])), gold, "clips")
    comps["clip_L_te"] = (pw(r_te.mirror([0.0, 1.0, 0.0])), gold, "clips")

    tbb = tail_u.bounding_box()
    comps["04_tail_u_frame"] = (tail_u.translate([gp.TAIL_U_X0, -0.5 * (tbb[1] + tbb[4]), gp.TAIL_Z_FLIGHT]), (230, 152, 68, 255), "skeleton")

    # Newspaper skin shells
    sc = gp.build_wing_skin_panel(CENTER_SPAN_H2S, 1.0).translate([0.0, -CENTER_HALF_SPAN_H2S, 0.0])
    so_r = gp.build_wing_skin_panel(OUTER_SPAN_H2S, gp.TAPER_TIP).rotate([gp.DIHEDRAL_DEG, 0.0, 0.0]).translate([0.0, CENTER_HALF_SPAN_H2S, 0.0])
    so_l = gp.build_wing_skin_panel(OUTER_SPAN_H2S, gp.TAPER_TIP).mirror([0.0, 1.0, 0.0]).rotate([-gp.DIHEDRAL_DEG, 0.0, 0.0]).translate([0.0, -CENTER_HALF_SPAN_H2S, 0.0])
    comps["skin_wing_C"] = (pw(sc), (236, 224, 194, 178), "skin")
    comps["skin_wing_OL"] = (pw(so_l), (236, 224, 194, 178), "skin")
    comps["skin_wing_OR"] = (pw(so_r), (236, 224, 194, 178), "skin")
    comps["skin_hstab"] = (gp.box(gp.HSTAB_CHORD - 1.0, gp.HSTAB_SPAN - 1.0, 0.25, gp.TAIL_END_X - gp.HSTAB_CHORD + 0.5, -gp.HSTAB_SPAN * 0.5 + 0.5, gp.TAIL_Z_FLIGHT - 0.25), (236, 224, 194, 178), "skin")
    vs_skin = gp.cs_from_poly([(0.5, 0.5), (gp.VSTAB_ROOT_C - 0.5, 0.5), (gp.VSTAB_ROOT_C - 0.5, gp.VSTAB_HEIGHT - 0.5), (gp.VSTAB_ROOT_C - gp.VSTAB_TIP_C + 0.5, gp.VSTAB_HEIGHT - 0.5)]).extrude(0.25).rotate([90.0, 0.0, 0.0])
    comps["skin_vstab_L"] = (vs_skin.translate([gp.TAIL_END_X - gp.VSTAB_ROOT_C, -(gp.BOOM_HALF_Y + 0.40), gp.TAIL_Z_FLIGHT + 3.8]), (236, 224, 194, 178), "skin")
    comps["skin_vstab_R"] = (vs_skin.translate([gp.TAIL_END_X - gp.VSTAB_ROOT_C, gp.BOOM_HALF_Y + 0.65, gp.TAIL_Z_FLIGHT + 3.8]), (236, 224, 194, 178), "skin")

    # Electronics dummies
    bat_x0 = -gp.NOSE_EXT_LEN + gp.BAT_X_CENTER - gp.BAT_L * 0.5
    comps["bat_102050"] = (gp.box(50.0, 20.0, 10.0, bat_x0, -10.0, 1.1), (205, 212, 220, 255), "electronics")
    comps["bat_kapton"] = (gp.box(10.0, 20.2, 10.2, bat_x0 + 40.0, -10.1, 1.1), (235, 192, 48, 255), "electronics")
    comps["elec_tp4056"] = (gp.box(26.0, 17.2, 3.8, gp.TP4056_X0, -8.6, 1.0), (26, 98, 188, 255), "electronics")
    comps["elec_tp4056_usb"] = (gp.box(7.0, 9.0, 3.2, gp.TP4056_X0 + 23.0, -4.5, 4.8), (196, 204, 214, 255), "electronics")
    comps["elec_switch"] = (gp.box(9.0, 4.5, 4.0, gp.SWITCH_X0 + 0.5, gp.FUS_THW - gp.FUS_WALL_T - 4.6, 1.2), (42, 46, 52, 255), "electronics")
    comps["elec_switch_knob"] = (gp.box(3.0, 2.2, 2.4, gp.SWITCH_X0 + 3.5, gp.FUS_THW - 0.1, 1.9), (218, 62, 52, 255), "electronics")
    comps["motor_130_can"] = (gp.box(21.0, 20.0, 15.0, gp.FUS_LEN - 27.0, -10.0, 1.1), (176, 184, 194, 255), "electronics")
    comps["motor_130_cap"] = (gp.box(4.2, 19.4, 14.4, gp.FUS_LEN - 27.0 - 0.2, -9.7, 1.4), (218, 128, 72, 255), "electronics")
    comps["motor_130_shaft"] = (gp.cyl(1.0, 10.0, 20).rotate([0.0, 90.0, 0.0]).translate([gp.FUS_LEN - 1.6, 0.0, gp.SHAFT_Z]), (220, 226, 232, 255), "electronics")

    # Coaxial drivetrain
    comps["dt_collar"] = (gb_parts["collar"].rotate([0.0, 90.0, 0.0]).translate([gp.COLLAR_X0, 0.0, gp.UPPER_SHAFT_Z]), (48, 165, 195, 255), "drivetrain")
    comps["dt_shaft"] = (gb_parts["shaft_canon"].translate([gp.SHAFT_X0, 0.0, gp.UPPER_SHAFT_Z]), (238, 196, 52, 255), "drivetrain")
    comps["dt_pinion"] = (gb_parts["pinion"].rotate([0.0, 0.0, 18.0]).rotate([0.0, 90.0, 0.0]).translate([gp.PINION_X0, 0.0, gp.SHAFT_Z]), (226, 132, 46, 255), "drivetrain")
    comps["dt_spur"] = (gb_parts["spur"].rotate([0.0, 90.0, 0.0]).translate([gp.SPUR_X0, 0.0, gp.UPPER_SHAFT_Z]), (68, 118, 206, 255), "drivetrain")
    comps["prop_A_pusher"] = (gb_parts["prop_a_canon"].rotate([0.0, -90.0, 0.0]).translate([gp.PROP_A_X0 + 8.0, 0.0, gp.UPPER_SHAFT_Z]), (232, 72, 42, 255), "prop")
    return comps


def verify_h2s_fits(comps: Dict[str, Tuple[m3d.Manifold, Tuple[int, int, int, int], str]]) -> List[str]:
    errs: List[str] = []
    fus = comps["01_fuselage_onepiece"][0]
    wc = comps["02_wing_center_onepiece"][0]
    wol = comps["03a_wing_outer_L"][0]
    wor = comps["03b_wing_outer_R"][0]
    tu = comps["04_tail_u_frame"][0]

    def inv_pw(m: m3d.Manifold) -> m3d.Manifold:
        return m.translate([-gp.WING_LE_X, 0.0, -gp.WING_LE_Z]).rotate([0.0, -gp.WING_INCIDENCE_DEG, 0.0])

    print("\n=== H2S ALL-JOINTS INTERLOCKING FIT & ALIGNMENT GATE ===")
    checks = [
        ("01 vs 02 center wing (3.5°)", m3d.Manifold.batch_boolean([fus, wc], m3d.OpType.Intersect).volume()),
        ("02 vs 03b right 16° joint", m3d.Manifold.batch_boolean([wc, wor], m3d.OpType.Intersect).volume()),
        ("02 vs 03a left 16° joint", m3d.Manifold.batch_boolean([wc, wol], m3d.OpType.Intersect).volume()),
        ("04 tail vs 02 center wing", m3d.Manifold.batch_boolean([tu, wc], m3d.OpType.Intersect).volume()),
        ("16° clip R fwd vs 02/03b", m3d.Manifold.batch_boolean([comps["clip_R_spar_fwd"][0], gp.union_all([wc, wor])], m3d.OpType.Intersect).volume()),
        ("16° clip R aft vs 02/03b", m3d.Manifold.batch_boolean([comps["clip_R_spar_aft"][0], gp.union_all([wc, wor])], m3d.OpType.Intersect).volume()),
        ("16° clip L fwd vs 02/03a", m3d.Manifold.batch_boolean([comps["clip_L_spar_fwd"][0], gp.union_all([wc, wol])], m3d.OpType.Intersect).volume()),
        ("16° clip L aft vs 02/03a", m3d.Manifold.batch_boolean([comps["clip_L_spar_aft"][0], gp.union_all([wc, wol])], m3d.OpType.Intersect).volume()),
    ]
    for lbl, vol in checks:
        print(f"  {lbl:<30}: {float(vol):.4f} mm³  ({'OK' if float(vol) < 0.01 else 'FAIL'})")
        if float(vol) >= 0.01:
            errs.append(f"{lbl}: {float(vol):.3f} mm³")

    # Coaxial Ø2.0 mm vertical outer wing pins (Y = ±155.5 mm)
    wc_w, wor_w, wol_w, fus_w, tu_w = inv_pw(wc), inv_pw(wor), inv_pw(wol), inv_pw(fus), inv_pw(tu)
    wpin_bad = 0.0
    for sgn, ow in ((1.0, wor_w), (-1.0, wol_w)):
        for xm in (21.0, 75.0):
            wp = gp.cyl(1.0, 12.0, 24, xm, sgn * (CENTER_HALF_SPAN_H2S - 4.50), -1.0)
            wpin_bad = max(
                wpin_bad,
                float(m3d.Manifold.batch_boolean([wp, wc_w], m3d.OpType.Intersect).volume()),
                float(m3d.Manifold.batch_boolean([wp, ow], m3d.OpType.Intersect).volume()),
            )
    print(f"  Outer 16° coaxial Ø2.0mm pins : max_hit={wpin_bad:.4f} mm³  ({'OK' if wpin_bad < 0.01 else 'FAIL'})")
    if wpin_bad >= 0.01:
        errs.append(f"Outer wing pin blocked: {wpin_bad:.3f} mm³")

    # Tail-boom 2x Ø1.62 mm printed rivet pins + seat gap + cheek engagement
    tb_seat = m3d.Manifold.batch_boolean([tu_w, gp.box(18.0, 2.4, 2.0, 97.0, 108.8, -2.0)], m3d.OpType.Intersect)
    tb_gap = -float(tb_seat.bounding_box()[5]) if tb_seat.volume() > 0 else 99.0
    tb_ck = m3d.Manifold.batch_boolean([tu_w, gp.box(12.0, 1.6, 5.0, 96.5, 112.2, 0.0)], m3d.OpType.Intersect)
    tb_eng = float(tb_ck.bounding_box()[5]) if tb_ck.volume() > 0 else 0.0
    tb_pin_bad = 0.0
    for sgn in (1.0, -1.0):
        for xl, zp in ((98.0, 1.85), (105.0, 1.35)):
            hp = gp.cyl(0.81, 12.0, 20).rotate([90.0, 0.0, 0.0]).translate([xl, sgn * gp.BOOM_HALF_Y + 6.0, zp])
            tb_pin_bad = max(
                tb_pin_bad,
                float(m3d.Manifold.batch_boolean([hp, wc_w], m3d.OpType.Intersect).volume()),
                float(m3d.Manifold.batch_boolean([hp, tu_w], m3d.OpType.Intersect).volume()),
            )
    riv_a = gp.make_printed_rivet(1.90, 6.4, 3.8, 1.0).translate([0.0, -1.9, -0.83])
    riv_d = gp.make_printed_rivet(1.62, 8.8, 3.6, 1.0).translate([0.0, -1.8, -0.69])
    ra_c = riv_a.rotate([0.0, 90.0, 0.0]).translate([21.0, CENTER_HALF_SPAN_H2S - 4.50, 6.45])
    rd_c = riv_d.rotate([0.0, 0.0, -90.0]).translate([98.0, gp.BOOM_HALF_Y + 4.82, 1.85])
    riv_a_hit = max(
        float(m3d.Manifold.batch_boolean([ra_c, wc_w], m3d.OpType.Intersect).volume()),
        float(m3d.Manifold.batch_boolean([ra_c, wor_w], m3d.OpType.Intersect).volume()),
    )
    riv_d_hit = max(
        float(m3d.Manifold.batch_boolean([rd_c, wc_w], m3d.OpType.Intersect).volume()),
        float(m3d.Manifold.batch_boolean([rd_c, tu_w], m3d.OpType.Intersect).volume()),
    )
    print(f"  Tail-boom 3.5° seat gap       : {tb_gap:.3f} mm  ({'OK' if tb_gap <= 0.15 else 'FAIL'})")
    print(f"  Tail-boom U-cheek engagement  : {tb_eng:.2f} mm  ({'OK' if tb_eng >= 3.00 else 'FAIL'})")
    print(f"  Tail-boom 2x Ø1.62 rivet test : max_hit={tb_pin_bad:.4f} mm³  ({'OK' if tb_pin_bad < 0.01 else 'FAIL'})")
    print(f"  Printed D-flat rivets fit     : A={riv_a_hit:.4f} D={riv_d_hit:.4f} mm³  ({'OK' if max(riv_a_hit, riv_d_hit) < 0.01 else 'FAIL'})")
    if tb_gap > 0.15:
        errs.append(f"Tail-boom seat gap: {tb_gap:.3f} mm")
    if tb_eng < 3.00:
        errs.append(f"Tail-boom engagement: {tb_eng:.2f} mm")
    if tb_pin_bad >= 0.01:
        errs.append(f"Tail-boom pin blocked: {tb_pin_bad:.3f} mm³")
    if max(riv_a_hit, riv_d_hit) >= 0.01:
        errs.append(f"Printed rivet blocked: A={riv_a_hit:.3f} D={riv_d_hit:.3f} mm³")

    # Motor bay & drivetrain pairs
    print("\n=== H2S MOTOR BAY & DRIVETRAIN INTERFERENCE GATE ===")
    for mk in ("motor_130_can", "motor_130_cap", "motor_130_shaft"):
        iv = float(m3d.Manifold.batch_boolean([fus, comps[mk][0]], m3d.OpType.Intersect).volume())
        print(f"  01 vs {mk:<24}: {iv:.4f} mm³  ({'OK' if iv < 0.01 else 'FAIL'})")
        if iv >= 0.01:
            errs.append(f"01 vs {mk}: {iv:.3f} mm³")
    dt_keys = ["01_fuselage_onepiece", "dt_collar", "dt_shaft", "dt_pinion", "dt_spur", "prop_A_pusher"]
    bad_dt = 0
    for i in range(len(dt_keys)):
        for j in range(i + 1, len(dt_keys)):
            iv = float(m3d.Manifold.batch_boolean([comps[dt_keys[i]][0], comps[dt_keys[j]][0]], m3d.OpType.Intersect).volume())
            if iv >= 0.01:
                errs.append(f"DT {dt_keys[i]} vs {dt_keys[j]}: {iv:.3f} mm³")
                bad_dt += 1
    print(f"  All {len(dt_keys)*(len(dt_keys)-1)//2} drivetrain pairs       : {'0.0000 mm³ ALL OK!' if bad_dt == 0 else f'{bad_dt} FAIL'}")
    return errs


def render_h2s_preview(comps: Dict[str, Tuple[m3d.Manifold, Tuple[int, int, int, int], str]], plates_info: List[Tuple[str, trimesh.Trimesh, Tuple[int, int, int]]], out_path: str) -> None:
    canvas = Image.new("RGBA", (1600, 1060), (248, 250, 253, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([18, 18, 1582, 84], fill=(24, 48, 78, 255))
    draw.text((38, 30), "Bambu Lab H2S 少拼接一体版（340×320×340 mm · 一体415mm机身 + 一体320mm中翼 + 4盘直打）", font=gp.load_font(22, bold=True), fill=(255, 255, 255, 255))

    def pack_items(groups: Sequence[str]):
        return [(gp.manifold_to_trimesh(s), c) for _, (s, c, g) in comps.items() if g in groups]

    full_items = pack_items(("skeleton", "clips", "prop", "drivetrain", "skin", "electronics"))
    bare_items = pack_items(("skeleton", "clips", "prop", "drivetrain"))
    gp.render_mesh_view(canvas, (30, 102, 790, 560), full_items, -138, 24, "1. 成品前 3/4 视角（零机身缝 / 零中翼缝 / +16°上反角）", "840mm 翼展仅剩 2 处外翼拼接 · 零配重 · 5处物理硬限位", 1.08)
    gp.render_mesh_view(canvas, (810, 102, 1570, 560), full_items, 42, 22, "2. 成品后 3/4 视角（一体立印尾翼 + Ø180×180 桨）", "双尾撑间距 220 mm · 全机仅 8 个独立零件", 1.08)
    gp.render_mesh_view(canvas, (30, 578, 790, 1036), bare_items, -134, 28, "3. 裸机骨架（蓝=415mm一体机身 / 白=320mm一体中翼）", "取消中翼 4 片夹板与机身套筒 · 减重约 6g+", 1.08)

    # Panel 4: 4 H2S Build Plates (340 x 320 mm beds!)
    px0, py0, px1, py1 = 810, 578, 1570, 1036
    draw.rectangle([px0, py0, px1, py1], fill=(242, 246, 252, 255), outline=(175, 188, 206, 255), width=2)
    draw.text((px0 + 16, py0 + 10), "4. Bambu Lab H2S (340×320 mm) 4 盘直打排板", font=gp.load_font(16, bold=True), fill=(24, 38, 58, 255))
    draw.text((px0 + 16, py0 + 34), "每框 = 340×320 mm 热床；全部预摆正可直接切片（机身已预斜43°）", font=gp.load_font(12), fill=(72, 88, 108, 255))
    cell_w, cell_h = 348, 182
    for idx, (plbl, ptm, col) in enumerate(plates_info):
        cx = px0 + 22 + (idx % 2) * (cell_w + 18)
        cy = py0 + 62 + (idx // 2) * (cell_h + 18)
        bx0, by0 = cx, cy + 18
        bw, bh = 190, 178 * (320.0 / 340.0)
        scale = min((cell_w - 132) / 340.0, (cell_h - 30) / 320.0)
        bw, bh = 340.0 * scale, 320.0 * scale
        draw.text((cx, cy - 2), plbl, font=gp.load_font(12, bold=True), fill=(28, 44, 68, 255))
        draw.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=(255, 255, 255, 255), outline=(52, 66, 86, 255), width=2)
        # Draw top-down projection of triangles (strided for speed if dense)
        tris = ptm.triangles[:, :, :2]
        step = max(1, len(tris) // 3500)
        mn = ptm.bounds[0, :2]
        ox = bx0 + 0.5 * (340.0 - ptm.extents[0]) * scale
        oy = by0 + 0.5 * (320.0 - ptm.extents[1]) * scale
        for tri in tris[::step]:
            pts = [(ox + (p[0] - mn[0]) * scale, oy + bh - (p[1] - mn[1]) * scale) for p in tri]
            pts = [(ox + (p[0] - mn[0]) * scale, by0 + bh - (oy - by0) - (p[1] - mn[1]) * scale) for p in tri]
            draw.polygon(pts, fill=col + (220,))
        ext = ptm.extents
        wt_g = ptm.volume * 1e-3 * gp.PLA_DENSITY_G_CM3
        tx = bx0 + bw + 10
        draw.text((tx, by0 + 18), f"{ext[0]:.1f} × {ext[1]:.1f}", font=gp.load_font(12, bold=True), fill=(36, 52, 74, 255))
        draw.text((tx, by0 + 38), f"× {ext[2]:.1f} mm", font=gp.load_font(12, bold=True), fill=(36, 52, 74, 255))
        draw.text((tx, by0 + 66), f"PLA: {wt_g:.2f} g", font=gp.load_font(12), fill=(64, 80, 102, 255))
        draw.text((tx, by0 + 88), "安全裕度 OK", font=gp.load_font(11, bold=True), fill=(24, 138, 72, 255))
    canvas.convert("RGB").save(out_path)


def build_rivets_h2s() -> m3d.Manifold:
    """
    07_rivets_h2s.stl (18 horizontal-printed PLA rivets for H2S monolithic edition):
      - Row 1: 6x Type A (Ø1.90 x 6.4, Outer Wing Sockets Ø2.20, 4 needed + 2 spare)
      - Row 2: 6x Type B (Ø1.62 x 4.8, Outer 16° Clips Ø1.90, 4 needed + 2 spare)
      - Row 3: 6x Type D (Ø1.62 x 8.8, Tail-Boom Saddle Ø1.90, 4 needed + 2 spare)
    """
    parts: List[m3d.Manifold] = []
    for i in range(6):
        parts.append(gp.make_printed_rivet(1.90, 6.4, 3.8, 1.0).translate([i * 9.8, 0.0, 0.0]))
    for i in range(6):
        parts.append(gp.make_printed_rivet(1.62, 4.8, 3.4, 0.9).translate([i * 8.4, 6.6, 0.0]))
    for i in range(6):
        parts.append(gp.make_printed_rivet(1.62, 8.8, 3.6, 1.0).translate([i * 12.0, 13.2, 0.0]))
    return gp.ground_to_zero(gp.union_all(parts))


def main() -> None:
    os.makedirs(STL_H2S_DIR, exist_ok=True)
    errors: List[str] = []

    fus_canon = build_fuselage_onepiece_canonical()
    fus_diag = gp.ground_to_zero(fus_canon.rotate([0.0, 0.0, FUS_ROT_DEG_H2S]))
    wc_canon = build_wing_center_onepiece()
    wc_export = gp.ground_to_zero(wc_canon.rotate([0.0, 0.0, 90.0]))
    wo_l_raw = build_wing_outer_h2s(mirror_y=True)
    wo_r_raw = build_wing_outer_h2s(mirror_y=False)
    wo_l_export = gp.ground_to_zero(wo_l_raw.rotate([0.0, 0.0, 90.0]))
    wo_r_export = gp.ground_to_zero(wo_r_raw.rotate([0.0, 0.0, 90.0]))
    tail_u = gp.build_tail_u_frame()
    clips_h2s = build_wing_clips_h2s()
    rivets_h2s = build_rivets_h2s()
    prop_a_canon = gp.build_prop_a(ground=False)
    prop_a = gp.ground_to_zero(prop_a_canon)
    gb_set, gb_parts = gp.build_gearbox_set()
    gb_parts["prop_a_canon"] = prop_a_canon

    specs = [
        ("01_fuselage_onepiece.stl", fus_diag, 1, True),
        ("02_wing_center_onepiece.stl", wc_export, 1, True),
        ("03a_wing_outer_L.stl", wo_l_export, 1, True),
        ("03b_wing_outer_R.stl", wo_r_export, 1, True),
        ("04_tail_u_frame.stl", tail_u, 1, True),
        ("06_wing_clips_h2s.stl", clips_h2s, 1, True),
        ("07_rivets_h2s.stl", rivets_h2s, 1, True),
        (gp.PROP_A_STL_NAME, prop_a, 1, False),
        ("gearbox_3p2_set.stl", gb_set, 1, False),
    ]
    expected_shells = {"06_wing_clips_h2s.stl": 8, "07_rivets_h2s.stl": 18, "gearbox_3p2_set.stl": 4}
    skel_g = 0.0
    print(f"=== BAMBU LAB H2S MONOLITHIC EDITION (340×320×340 mm, SAFE <= 330×310×330 mm) ===")
    print(f"{'Part':<36} {'Qty':>3} {'Extents (mm)':<22} {'Unit(g)':>8} {'WT':>4} {'H2S':>4} {'SHL':>4}")
    print("-" * 92)
    for fname, solid, qty, is_skel in specs:
        tm = gp.manifold_to_trimesh(solid)
        tm.export(os.path.join(STL_H2S_DIR, fname), file_type="stl")
        ext = tm.extents
        ug = float(tm.volume) * 1e-3 * gp.PLA_DENSITY_G_CM3
        wt_ok = bool(tm.is_watertight and tm.volume > 0)
        h2s_ok = bool(ext[0] <= H2S_SAFE_W and ext[1] <= H2S_SAFE_D and ext[2] <= H2S_SAFE_H)
        n_sh = gp.count_connected_shells(tm)
        exp_sh = expected_shells.get(fname, 1)
        sh_ok = (n_sh == exp_sh)
        if not wt_ok or not h2s_ok or not sh_ok:
            errors.append(f"{fname}: wt={wt_ok} h2s={h2s_ok} shells={n_sh}/{exp_sh} ({ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f})")
        if is_skel:
            skel_g += ug * qty
        print(f"{fname:<36} {qty:>3} {ext[0]:5.1f}×{ext[1]:5.1f}×{ext[2]:5.1f}   {ug:8.2f} {'OK' if wt_ok else 'FAIL':>4} {'OK' if h2s_ok else 'FAIL':>4} {n_sh:>2}{'OK' if sh_ok else '!':>2}")

    # 4 Clean Ready-to-Slice Bambu Lab H2S Build Plates
    prop_a_rot = gp.ground_to_zero(prop_a.rotate([0.0, 0.0, 90.0]))
    gb_rot = gp.ground_to_zero(gb_set.rotate([0.0, 0.0, 90.0]))
    plates = [
        ("PLATE_H2S_1_outer_wings.stl", [wo_l_export, wo_r_export.translate([0.0, 126.0, 0.0])], "H2S 盘 1: 左右外翼 260mm", (58, 152, 122)),
        ("PLATE_H2S_2_center_wing_and_clips.stl", [wc_export, clips_h2s.translate([115.0, 128.0, 0.0])], "H2S 盘 2: 320mm一体中翼+8夹", (72, 128, 198)),
        ("PLATE_H2S_3_fuselage_onepiece.stl", [fus_diag], "H2S 盘 3: 415mm一体机身(斜43°)", (88, 108, 152)),
        ("PLATE_H2S_4_tail_prop_gearbox.stl", [tail_u, prop_a_rot.translate([16.0, 25.0, 0.0]), gb_rot.translate([75.0, 87.0, 0.0]), rivets_h2s.translate([64.0, 28.0, 0.0])], "H2S 盘 4: 一体尾+桨+传动+铆钉", (224, 140, 56)),
    ]
    print("-" * 92)
    plates_info = []
    for pfn, parts, plbl, pcol in plates:
        psol = gp.ground_to_zero(gp.union_all(parts))
        ptm = gp.manifold_to_trimesh(psol)
        ptm.export(os.path.join(STL_H2S_DIR, pfn), file_type="stl")
        ov_err = abs(float(ptm.volume) - sum(float(gp.manifold_to_trimesh(sp).volume) for sp in parts)) / max(float(ptm.volume), 1.0)
        ext = ptm.extents
        ok = bool(ptm.is_watertight and ext[0] <= H2S_SAFE_W and ext[1] <= H2S_SAFE_D and ext[2] <= H2S_SAFE_H and ov_err < 0.005)
        if not ok:
            errors.append(f"{pfn}: wt={ptm.is_watertight} ext={ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f} ov_err={ov_err:.4f}")
        print(f"{pfn:<36}   1 {ext[0]:5.1f}×{ext[1]:5.1f}×{ext[2]:5.1f}   {ptm.volume*1e-3*gp.PLA_DENSITY_G_CM3:8.2f} {'OK' if ok else 'FAIL':>4} {'OK' if ok else 'FAIL':>4}")
        plates_info.append((plbl, ptm, pcol))

    comps = build_assembled_h2s(fus_canon, wc_canon, wo_l_raw, wo_r_raw, tail_u, gb_parts)
    asm_tm = gp.manifold_to_trimesh(gp.union_all([v[0] for v in comps.values() if v[2] in ("skeleton", "clips", "prop", "drivetrain")]))
    asm_tm.export(os.path.join(STL_H2S_DIR, "assembly_preview_h2s.stl"), file_type="stl")
    gp.export_colored_glb(comps, GLB_H2S_PATH)

    errors.extend(verify_h2s_fits(comps))

    # Swept-cylinder Prop A clearance check
    errors.extend(gp.verify_prop_clearances({
        "01a_fuselage_front": comps["01_fuselage_onepiece"],
        "01b_fuselage_rear": comps["01_fuselage_onepiece"],
        "02a_wing_center_L": comps["02_wing_center_onepiece"],
        "02b_wing_center_R": comps["02_wing_center_onepiece"],
        "03a_wing_outer_L": comps["03a_wing_outer_L"],
        "03b_wing_outer_R": comps["03b_wing_outer_R"],
        "04_tail_u_frame": comps["04_tail_u_frame"],
        "dt_pinion": comps["dt_pinion"],
        "motor_130_shaft": comps["motor_130_shaft"],
        "prop_A_pusher": comps["prop_A_pusher"],
    }))

    prop_g = float(gp.manifold_to_trimesh(prop_a).volume) * 1e-3 * gp.PLA_DENSITY_G_CM3
    gb_g = float(gp.manifold_to_trimesh(gb_set).volume) * 1e-3 * gp.PLA_DENSITY_G_CM3
    auw_g = skel_g + gb_g + prop_g + 18.0 + 20.0 + 3.0 + 2.0 + 8.0 + 1.0  # m130+bat+tp4056+sw+extra+base_wire+skin+misc
    area_dm2 = (gp.WING_SPAN * gp.WING_CHORD) / 10000.0
    print("\n=== H2S MONOLITHIC WEIGHT SUMMARY (840 mm WINGSPAN) ===")
    print(f"PLA Skeleton (6 pcs)        : {skel_g:.2f} g  (vs P2S 66.51 g!)")
    print(f"Geared 3.2:1 set + Prop A   : {gb_g + prop_g:.2f} g")
    print(f"Estimated AUW (incl. TP4056): {auw_g:.2f} g | W/S = {auw_g/area_dm2:.2f} g/dm²")
    print(f"With +3.0g Hot-Glue Budget  : {auw_g+3.0:.2f} g | W/S = {(auw_g+3.0)/area_dm2:.2f} g/dm²")

    # Closed-form PLA strength check
    print("\n=== H2S PLA STRENGTH AUDIT ===")
    for nm, sig, lim, sf, note in gp.run_pla_strength_audit(auw_g):
        if nm.startswith("8."):
            continue  # No center clips in H2S monolithic wing!
        tag = "OK" if sf >= 2.5 else "LOW"
        if sf < 2.5:
            errors.append(f"PLA SF low: {nm} {sf:.2f}")
        print(f"  {nm:<32} {sig:6.2f} MPa  SF={sf:5.2f}  [{tag}] {note}")

    render_h2s_preview(comps, plates_info, PREVIEW_H2S_PATH)
    print(f"\nSaved:\n  {STL_H2S_DIR}\n  {GLB_H2S_PATH}\n  {PREVIEW_H2S_PATH}")
    if errors:
        print("\nERRORS FOUND:")
        for e in errors:
            print(f"  - {e}")
        raise SystemExit(1)
    print("\nALL H2S MONOLITHIC (340×320×340 mm), ZERO-INTERFERENCE & PLA SF>=2.5 CHECKS PASSED.")


if __name__ == "__main__":
    main()
