#!/usr/bin/env python3
"""Re-render crisp unskewed multi-engine aero report with JSBSim AVL-trim vs nose-heavy comparison."""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AERO_DIR = os.path.dirname(os.path.abspath(__file__))
if AERO_DIR not in sys.path:
    sys.path.insert(0, AERO_DIR)

import verify_multi_engine_aero as m

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    res = json.load(open(os.path.join(AERO_DIR, "multi_engine_aero_results.json"), encoding="utf-8"))
    p2s_mit = json.load(open(os.path.join(AERO_DIR, "v132_aero_results.json"), encoding="utf-8"))
    h2s_mit = json.load(open(os.path.join(AERO_DIR, "h2s_aero_results.json"), encoding="utf-8"))
    res["stability_3d"]["avl"]["P2S"] = p2s_mit["avl_cases"][0]
    res["stability_3d"]["avl"]["H2S"] = h2s_mit["avl_cases"][0]
    res["stability_3d"]["aerosandbox"]["P2S"] = m.run_aerosandbox_case("P2S", p2s_mit["mass_total_g"], p2s_mit["cg_nose_mm"][0], p2s_mit["cg_nose_mm"][1])
    res["stability_3d"]["aerosandbox"]["H2S"] = m.run_aerosandbox_case("H2S", h2s_mit["mass_total_g"], h2s_mit["cg_nose_mm"][0], h2s_mit["cg_nose_mm"][1])
    q_h = h2s_mit["qprop_results"]["std_130"]
    q_p = p2s_mit["qprop_results"]["std_130"]["cases"]

    def make_cfg(variant: str, use_avl: bool) -> dict:
        base = dict(res["stability_3d"]["aerosandbox"][variant])
        if use_avl:
            base["alpha_trim_deg"] = res["stability_3d"]["avl"][variant]["alpha_trim_deg"]
            base["CL_trim"] = res["stability_3d"]["avl"][variant]["CL_trim"]
        return base

    j_h41 = m.run_jsbsim_6dof("H2S", h2s_mit["mass_total_g"], h2s_mit["cg_nose_mm"][0], h2s_mit["cg_nose_mm"][1], make_cfg("H2S", True), "4.15V", q_h["4.15V"]["T0_g"], q_h["4.15V"]["V_max_level_ms"])
    j_h37 = m.run_jsbsim_6dof("H2S", h2s_mit["mass_total_g"], h2s_mit["cg_nose_mm"][0], h2s_mit["cg_nose_mm"][1], make_cfg("H2S", True), "3.70V", q_h["3.70V"]["T0_g"], q_h["3.70V"]["V_max_level_ms"])
    j_p37 = m.run_jsbsim_6dof("P2S", p2s_mit["mass_total_g"], p2s_mit["cg_nose_mm"][0], p2s_mit["cg_nose_mm"][1], make_cfg("P2S", True), "3.70V", q_p["3.70V_bare"]["T0_g"], q_p["3.70V_bare"]["V_max_level_ms"])
    j_h37_asb = m.run_jsbsim_6dof("H2S", h2s_mit["mass_total_g"], h2s_mit["cg_nose_mm"][0], h2s_mit["cg_nose_mm"][1], make_cfg("H2S", False), "3.70V", q_h["3.70V"]["T0_g"], q_h["3.70V"]["V_max_level_ms"])

    for lbl, jr in [("H2S 4.15V AVL", j_h41), ("H2S 3.70V AVL", j_h37), ("P2S 3.70V AVL", j_p37), ("H2S 3.70V ASB", j_h37_asb)]:
        print(f"  {lbl:<14}: Vy={jr['climb_Vy_ms']:+.3f} m/s @ {jr['V_climb_ms']:.2f} m/s | h@25s={jr['h_at_25s_m']:.2f} m | glide=-{jr['glide_Vsink_ms']:.3f} @ {jr['V_glide_ms']:.2f} (L/D={jr['glide_LD']:.1f}) | phi 10->{jr['phi_after_20s_deg']:.2f}")

    res["jsbsim_6dof_avl_trim"] = {
        k: {kk: vv for kk, vv in v.items() if kk != "trace"}
        for k, v in [("H2S_4.15V", j_h41), ("H2S_3.70V", j_h37), ("P2S_3.70V", j_p37)]
    }
    with open(os.path.join(AERO_DIR, "multi_engine_aero_results.json"), "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=130)
    fig.patch.set_facecolor("#F6F9FD")
    fig.suptitle("多引擎独立交叉验证报告：Stanford SU2 CFD / NeuralFoil / AeroSandbox / MIT AVL / JSBSim 6-DOF", fontsize=14, fontweight="bold", color="#18304E", y=0.97)

    # Panel 1: 2D Airfoil
    ax = axes[0, 0]
    nf_r = res["airfoil_2d"]["neuralfoil"]
    su2_r = [r for r in res["airfoil_2d"]["su2"] if r.get("ok")]
    xf_a = res["airfoil_2d"]["xfoil_summary"]
    ax.plot(nf_r["CD"], nf_r["CL"], "-", color="#E07828", lw=2.3, label=f"NeuralFoil 0.3.3 (L/D={nf_r['LD_max']:.1f}, CLmax={nf_r['CL_max']:.2f})")
    ax.plot([r["CD"] for r in su2_r], [r["CL"] for r in su2_r], "s--", color="#C83232", ms=6.5, lw=1.8, label="SU2 v8.6.0 INS CFD (rmsP=-7.0)")
    for r in su2_r:
        ax.annotate(f"{r['alpha_deg']:.0f}°", (r["CD"], r["CL"]), xytext=(5, -4), textcoords="offset points", fontsize=8, color="#A82020")
    ax.scatter([xf_a["CD_LD_max"]], [xf_a["CL_LD_max"]], s=95, color="#2868B8", zorder=5, label=f"MIT XFOIL 6.99 最优 (L/D={xf_a['LD_max']:.1f}, CLmax={xf_a['CL_max']:.2f})")
    ax.set_title("1. 2D 翼型极曲线 CL vs CD（Re=43,000）", fontweight="bold")
    ax.set_xlabel("阻力系数 CD"); ax.set_ylabel("升力系数 CL")
    ax.set_xlim(0.0, 0.14); ax.set_ylim(-0.1, 1.35)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel 2: 3D Stability (AVL vs AeroSandbox, unskewed!)
    ax = axes[0, 1]
    avl_p, avl_h = res["stability_3d"]["avl"]["P2S"], res["stability_3d"]["avl"]["H2S"]
    asb_p, asb_h = res["stability_3d"]["aerosandbox"]["P2S"], res["stability_3d"]["aerosandbox"]["H2S"]
    v_labels = ["P2S\nSM (%)", "H2S\nSM (%)", "P2S\n螺旋 B (×10)", "H2S\n螺旋 B (×10)"]
    x = np.arange(4); w = 0.34
    b1 = [avl_p["SM_pct"], avl_h["SM_pct"], avl_p["spiral_B"] * 10, avl_h["spiral_B"] * 10]
    b2 = [asb_p["SM_pct"], asb_h["SM_pct"], asb_p["spiral_B"] * 10, asb_h["spiral_B"] * 10]
    ax.bar(x - w / 2, b1, w, label="MIT AVL 3.52", color="#2868B8")
    ax.bar(x + w / 2, b2, w, label="AeroSandbox 4.2.10 VLM", color="#24945C")
    for i, (va, vb) in enumerate(zip(b1, b2)):
        ax.text(i - w / 2, va + 0.35, f"{va:.1f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, vb + 0.35, f"{vb:.1f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(10.0, color="#C83232", ls="--", lw=1.3, label="目标底线 (SM≥10% / B≥1.0)")
    dx_p = abs(asb_p["x_np_mm"] - avl_p["x_np_mm"]) / 1.2
    dx_h = abs(asb_h["x_np_mm"] - avl_h["x_np_mm"]) / 1.2
    ax.set_title(f"2. 3D 稳定性跨引擎对比（Xnp 误差仅 {min(dx_p, dx_h):.1f}–{max(dx_p, dx_h):.1f}% 弦长）", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(v_labels, fontsize=9)
    ax.set_ylim(0, 23.0)
    ax.text(0.02, 0.90, "注：NASA VSPAERO v7.2.2 垂尾尾涡奇点未收敛（已如实标注）", transform=ax.transAxes, fontsize=7.5, color="#7A4A10", bbox=dict(boxstyle="round,pad=0.25", fc="#FFF6E5", ec="#E0B870"))
    ax.legend(fontsize=8, loc="upper right"); ax.grid(axis="y", alpha=0.3)

    # Panel 3: JSBSim 6-DOF altitude trajectory
    ax = axes[1, 0]
    ax.plot(j_h41["trace"]["t"], j_h41["trace"]["h_m"], color="#C83232", lw=2.3, label=f"H2S 4.15V AVL配平 (爬{j_h41['climb_Vy_ms']:+.2f}/滑-{j_h41['glide_Vsink_ms']:.2f})")
    ax.plot(j_h37["trace"]["t"], j_h37["trace"]["h_m"], color="#24945C", lw=2.3, label=f"H2S 3.70V AVL配平 (爬{j_h37['climb_Vy_ms']:+.2f}/滑-{j_h37['glide_Vsink_ms']:.2f})")
    ax.plot(j_p37["trace"]["t"], j_p37["trace"]["h_m"], color="#2868B8", lw=2.1, ls="--", label=f"P2S 3.70V AVL配平 (爬{j_p37['climb_Vy_ms']:+.2f}/滑-{j_p37['glide_Vsink_ms']:.2f})")
    ax.plot(j_h37_asb["trace"]["t"], j_h37_asb["trace"]["h_m"], color="#888888", lw=1.6, ls=":", label=f"H2S 3.70V 偏头重对比 (爬{j_h37_asb['climb_Vy_ms']:+.2f})")
    ax.axvline(25.0, color="#555", ls=":", lw=1.4, label="t=25s 断电滑翔")
    ax.set_title("3. JSBSim 6-DOF 自由飞高度轨迹（25s 动力 + 20s 滑翔）", fontweight="bold")
    ax.set_xlabel("时间 t (s)"); ax.set_ylabel("海拔高度 h (m)")
    ax.legend(fontsize=7.6, loc="best"); ax.grid(alpha=0.3)

    # Panel 4: JSBSim 6-DOF bank angle recovery & airspeed
    ax = axes[1, 1]
    ax.plot(j_h37["trace"]["t"], j_h37["trace"]["phi_deg"], color="#24945C", lw=2.2, label=f"H2S 滚转角 φ (20s后 {j_h37['phi_after_20s_deg']:.2f}°)")
    ax.plot(j_p37["trace"]["t"], j_p37["trace"]["phi_deg"], color="#2868B8", lw=2.0, ls="--", label=f"P2S 滚转角 φ (20s后 {j_p37['phi_after_20s_deg']:.2f}°)")
    ax.axhline(0.0, color="#666", lw=0.9)
    ax2 = ax.twinx()
    ax2.plot(j_h37["trace"]["t"], j_h37["trace"]["V_ms"], color="#E07828", lw=1.6, alpha=0.85, label="H2S 空速 V (m/s)")
    ax2.set_ylabel("空速 V (m/s)", color="#E07828")
    ax.set_title("4. JSBSim 6-DOF 侧倾自改平响应（初始 φ=+10°）与空速", fontweight="bold")
    ax.set_xlabel("时间 t (s)"); ax.set_ylabel("滚转角 φ (°)")
    ll, lb = ax.get_legend_handles_labels(); rr, rb = ax2.get_legend_handles_labels()
    ax.legend(ll + rr, lb + rb, fontsize=7.8, loc="upper right"); ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(AERO_DIR, "multi_engine_aero_report.png"), dpi=130)
    plt.close(fig)
    print("Saved clean aero/multi_engine_aero_report.png!")


if __name__ == "__main__":
    main()
