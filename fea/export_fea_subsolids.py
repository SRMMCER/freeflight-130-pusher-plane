#!/usr/bin/env python3
"""Export clean watertight sub-solids for dual-engine (CalculiX C3D10 + NGSolve p=2) FEA."""

from __future__ import annotations

import os
import sys

import manifold3d as m3d

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

import generate_plane as gp
import generate_plane_h2s as h2s

OUT_DIR = r"C:\Users\samie\.gemini\antigravity\brain\b4c2a82f-729e-43b9-b878-99ef2d1f9984\scratch\multi_fea_work"


def export_solid(name: str, solid: m3d.Manifold) -> None:
    tm = gp.manifold_to_trimesh(solid)
    assert tm.is_watertight and tm.volume > 0, f"{name} is not watertight!"
    p = os.path.join(OUT_DIR, f"{name}.stl")
    tm.export(p, file_type="stl")
    print(f"Exported {name}.stl | ext={tm.extents.round(2)} | vol={tm.volume:.1f} mm^3 | WT={tm.is_watertight}")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Right boom front saddle + boom arm from 04_tail_u_frame (X_tail=0..165, Y=100..120, Z=0..15)
    tu = gp.build_tail_u_frame().translate([0.0, -gp.HSTAB_SPAN * 0.5, 0.0])
    tu_boom = m3d.Manifold.batch_boolean([tu, gp.box(165.0, 22.0, 14.0, -1.0, 99.0, -1.0)], m3d.OpType.Intersect)
    export_solid("sub_tail_boom_saddle", tu_boom)

    # 2. Local wing bay around right boom_boss & boom_spine from H2S 02_wing_center_onepiece (Y=92..128)
    wc = h2s.build_wing_center_onepiece().translate([0.0, -h2s.CENTER_HALF_SPAN_H2S, 0.0])
    wc_boss = m3d.Manifold.batch_boolean([wc, gp.box(85.0, 36.0, 12.0, 40.0, 92.0, -1.0)], m3d.OpType.Intersect)
    export_solid("sub_wing_boom_boss", wc_boss)

    # 3. Right half of H2S 02_wing_center_onepiece (Y=0..160) for symmetric 4G pull-up
    wc_half = m3d.Manifold.batch_boolean([wc, gp.box(130.0, 165.0, 12.0, -5.0, 0.0, -1.0)], m3d.OpType.Intersect)
    export_solid("sub_h2s_wing_half", wc_half)

    # 4. H2S monolithic 01_fuselage_onepiece in canonical orientation (X=-100..315)
    fus = h2s.build_fuselage_onepiece_canonical()
    export_solid("sub_h2s_fuselage_canon", fus)

    # 5. P2S 02a_wing_center_L direct benchmark
    w02a = gp.build_wing_center_half(mirror_y=True)
    export_solid("sub_p2s_wing_02a", w02a)


if __name__ == "__main__":
    main()
