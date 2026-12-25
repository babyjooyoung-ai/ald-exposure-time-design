"""run3_figures.py (v2) — report figures from results_validation.json, results_design.json, results_cycles.json"""
import json, numpy as np, os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ald_model import *

V = json.load(open(os.path.join(HERE, 'results_validation.json')))
D = json.load(open(os.path.join(HERE, 'results_design.json')))
CY = json.load(open(os.path.join(HERE, 'results_cycles.json'))) if os.path.exists(os.path.join(HERE, 'results_cycles.json')) else None
OUT = os.path.join(HERE, 'fig') + os.sep; os.makedirs(OUT, exist_ok=True)

C = dict(TMA="#0072B2", H2O="#D55E00", green="#009E73", purple="#CC79A7", yellow="#E69F00", grey="#7f7f7f", black="#222222", sky="#56B4E9")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "figure.dpi": 200, "savefig.dpi": 300, "legend.frameon": False})
d = D["d"]; T = D["T"]; q = D["q"]; P = D["p_nom"]; PL = D["p_low"]

# ---- Fig.1 schematic ----
fig, ax = plt.subplots(figsize=(6.4, 3.0)); ax.set_axis_off(); ax.grid(False)
ax.add_patch(Rectangle((0, 0), 10, 3.2, color="#dfe7ef")); ax.add_patch(Rectangle((4.2, 0.4), 1.6, 2.8, color="white"))
ax.text(5.0, 3.35, "reactor gas: p, T  (n0 = p/kBT)", ha="center", va="bottom", fontsize=8)
for x in [4.5, 5.0, 5.5]: ax.add_patch(FancyArrowPatch((x, 3.3), (x, 2.75), arrowstyle="-|>", mutation_scale=8, color=C["TMA"]))
ax.add_patch(FancyArrowPatch((6.0, 3.0), (6.0, 0.5), arrowstyle="-|>", mutation_scale=9, color=C["black"]))
ax.text(6.12, 1.8, "z", fontsize=9); ax.text(6.12, 3.0, "z=0 (entrance)", fontsize=7, va="center"); ax.text(6.12, 0.45, "z=L (bottom)", fontsize=7, va="center")
ax.annotate("", xy=(4.2, 0.2), xytext=(5.8, 0.2), arrowprops=dict(arrowstyle="<->", lw=0.8)); ax.text(5.0, -0.05, "d(z) = d0 − 2·thickness(z)", ha="center", va="top", fontsize=7.5)
ax.text(2.0, 1.8, "Knudsen diffusion\n$D_K=\\frac{1}{3}\\bar v d$,  $A=\\pi d^2/4$\n$\\bar v=\\sqrt{8RT/\\pi M}$", ha="center", va="center", fontsize=8)
ax.text(8.2, 2.0, "wall adsorption (Langmuir)\n$-\\frac{\\partial\\theta}{\\partial t}=\\frac{\\bar v}{4}s_0\\,\\theta\\,n/q$\n$S/V=4/d$", ha="center", va="center", fontsize=8)
ax.text(5.0, 1.6, "$\\frac{\\partial n}{\\partial t}=\\frac{1}{A}\\frac{\\partial}{\\partial z}\\left(A D_K\\frac{\\partial n}{\\partial z}\\right)-\\frac{S}{V}\\frac{\\bar v}{4}s_0\\theta n$", ha="center", va="center", fontsize=7.5, bbox=dict(boxstyle="round", fc="white", ec="#999"))
ax.set_xlim(0, 10); ax.set_ylim(-0.4, 3.8); fig.tight_layout(); fig.savefig(OUT + "fig1_model_schematic.png"); plt.close(fig)

# ---- Fig.2 consistency checks (4 panels) ----
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.4))
m = HoleALD(geometry="slab", d=500e-9, AR=600, T=523.15, M=0.1, s0=1e-2, q=4e18, N=600)
r = m.pulse(100.0, 0.1); x = m.z / m.d0; c = r["coverage"]
axs[0].plot(x, c, color=C["TMA"], lw=1.6)
i = np.argmin(abs(c - 0.5)); slope = (c[i+1]-c[i-1])/(x[i+1]-x[i-1]); xx = np.linspace(x[i]-60, x[i]+60, 2)
axs[0].plot(xx, 0.5 + slope*(xx-x[i]), "--", color=C["yellow"], lw=1.2)
v1 = [v for v in V["V1_arts_slope"] if abs(v["s0_in"]-1e-2) < 1e-9][0]
axs[0].text(0.03, 0.06, f"s0,in = 1.0e-2\ns0,out = 13.9·slope²\n      = {v1['s0_out']:.2e}", transform=axs[0].transAxes, fontsize=6.5)
axs[0].set_xlabel("distance / gap H"); axs[0].set_ylabel("coverage"); axs[0].set_title("(a) Arts slope relation", fontsize=8); axs[0].set_xlim(0, 600); axs[0].set_ylim(0, 1.05)
ARs = [v["AR"] for v in V["V2_gordon"]]
axs[1].loglog(ARs, [v["E_gordon"] for v in V["V2_gordon"]], "s-", color=C["grey"], lw=1.4, ms=4, label="Gordon 2003")
axs[1].loglog(ARs, [v["E99"] for v in V["V2_gordon"]], "o-", color=C["TMA"], lw=1.4, ms=4, label="this work (s0=1)")
for v in V["V2_gordon"]: axs[1].annotate(f"{v['ratio99']:.2f}", (v["AR"], v["E99"]), textcoords="offset points", xytext=(4, -9), fontsize=6.5, color=C["TMA"])
axs[1].set_xlabel("aspect ratio"); axs[1].set_ylabel("min. exposure (Pa·s)"); axs[1].set_title("(b) transport limit", fontsize=8); axs[1].legend(fontsize=6, loc="upper left")
pts = V["V3_scaling"]["points"]; ex = np.array([p["exposure"] for p in pts]); xh = np.array([p["x_half"] for p in pts]); late = ex >= 2.0
axs[2].loglog(ex[~late], xh[~late], "o", mfc="white", color=C["H2O"], ms=5, label="excluded (front forming)")
axs[2].loglog(ex[late], xh[late], "o", color=C["H2O"], ms=5, label="fitted (E ≥ 2 Pa·s)")
sl = V["V3_scaling"]["loglog_slope_late"]; b = np.exp(np.mean(np.log(xh[late]) - sl*np.log(ex[late])))
axs[2].loglog(ex, b*ex**sl, "-", color=C["H2O"], lw=1.1, label=f"slope {sl:.2f}")
axs[2].loglog(ex, xh[-1]*np.sqrt(ex/ex[-1]), "--", color=C["grey"], lw=1.0, label="slope 0.5")
axs[2].set_xlabel("exposure (Pa·s)"); axs[2].set_ylabel("half-coverage depth / d"); axs[2].set_title("(c) √E scaling (AR 400)", fontsize=8); axs[2].legend(fontsize=5.5, loc="lower right")
v4 = V["V4_planar_limit"]
for prec in ["TMA", "H2O"]:
    rows = [r for r in v4 if r["prec"] == prec]
    axs[3].plot([r["AR"] for r in rows], [r["ratio"] for r in rows], "o-", color=C[prec], ms=4, lw=1.3, label=prec)
axs[3].axhline(1.0, color=C["grey"], ls="--", lw=0.9); axs[3].set_ylim(0.95, 1.10); axs[3].set_xscale("log")
axs[3].set_xlabel("aspect ratio"); axs[3].set_ylabel("t_min / t95,planar"); axs[3].set_title("(d) reaction limit (AR→0)", fontsize=8); axs[3].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(OUT + "fig2_validation.png"); plt.close(fig)

# ---- Fig.3 profiles ----
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, prec in zip(axs, ["TMA", "H2O"]):
    z = np.array(D["D3_profiles_AR50"][prec]["z_over_d"]); prof = D["D3_profiles_AR50"][prec]["profiles"]; keys = sorted(prof, key=float)
    cmap = plt.get_cmap("Blues" if prec == "TMA" else "Oranges")
    for k, key in enumerate(keys):
        col = cmap(0.35 + 0.6 * k / (len(keys) - 1)); ax.plot(z, prof[key], color=col, lw=1.5, label=f"{float(key):g} s")
    tmin = [r for r in D["D1_tmin_vs_AR"] if r["AR"] == 50][0][prec]["t_min"]
    ax.axhline(0.95, color=C["grey"], lw=0.8, ls=":")
    ax.set_title(f"{prec}, AR=50, d=100 nm, {P:g} Pa, α={3*PRECURSORS[prec]['s0']*50**2:.1f}\n(t_min = {tmin:.3f} s for bottom coverage ≥ 0.95)", fontsize=7.5)
    ax.set_xlabel("depth z/d"); ax.set_xlim(0, 50); ax.legend(fontsize=6, title="pulse time", title_fontsize=6, loc="lower left", ncol=2)
axs[0].set_ylabel("coverage (fresh surface, per half-cycle)"); axs[0].set_ylim(0, 1.05)
fig.tight_layout(); fig.savefig(OUT + "fig3_profiles_AR50.png"); plt.close(fig)

# ---- Fig.4 t_min vs AR (planar t95 corrected) + pressure-time ----
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
rows = D["D1_tmin_vs_AR"]; ARs = [r["AR"] for r in rows]
for prec in ["TMA", "H2O"]:
    axs[0].plot(ARs, [r[prec]["t_min"] for r in rows], "o-", color=C[prec], lw=1.6, ms=5, label=f"{prec} (s0={PRECURSORS[prec]['s0']:.1e})")
    t95 = rows[0][prec]["t95_planar"]; axs[0].axhline(t95, color=C[prec], lw=0.9, ls="--")
    axs[0].text(24, t95 * (0.84 if prec == "TMA" else 0.86), f"planar limit t95 = 2.996·τ = {t95:.3f} s", fontsize=6.5, color=C[prec], va="top")
    for r in rows: axs[0].annotate(f"{r[prec]['t_min']:.3f}", (r["AR"], r[prec]["t_min"]), textcoords="offset points", xytext=(0, 5), fontsize=6.5, ha="center", color=C[prec])
axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[0].set_xlabel("aspect ratio L/d"); axs[0].set_ylabel("minimum pulse time (s) @ 20 Pa")
axs[0].set_title("(a) minimum pulse time vs. AR (bottom cov. ≥ 0.95)", fontsize=8); axs[0].legend(fontsize=6.5, loc="upper left"); axs[0].set_ylim(0.03, 0.5)
axs[0].set_xticks([10, 20, 50, 100]); axs[0].set_xticklabels(["10", "20", "50", "100"])
d2 = D["D2_pressure_time"]
axs[1].bar([str(int(r["p"])) for r in d2], [r["exposure"] for r in d2], color=C["TMA"], width=0.55)
for i, r in enumerate(d2): axs[1].text(i, r["exposure"] + 0.03, f"t_min={r['t_min']:.3f} s\nE={r['exposure']:.2f} Pa·s", ha="center", fontsize=7)
axs[1].set_ylim(0, 2.6); axs[1].set_xlabel("TMA partial pressure (Pa)"); axs[1].set_ylabel("minimum exposure p·t_min (Pa·s)"); axs[1].set_title("(b) pressure–time equivalence (TMA, AR=50)", fontsize=8)
fig.tight_layout(); fig.savefig(OUT + "fig4_tmin_AR_pressure.png"); plt.close(fig)

# ---- Fig.5 sensitivity + spec map with both pressures ----
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2)); ax = axs[0]
for prec in ["TMA", "H2O"]:
    rows = D["D4_sensitivity"][prec]["rows"]; lo, hi = PRECURSORS[prec]["s0_range"]; ax.axvspan(lo, hi, color=C[prec], alpha=0.10, lw=0)
    for AR, mk in [(20, "^"), (50, "o"), (100, "s")]:
        s = [r["s0"] for r in rows if r["AR"] == AR and r["p"] == P]; t = [r["t_min"] for r in rows if r["AR"] == AR and r["p"] == P]
        ax.plot(s, t, marker=mk, ms=3.5, lw=1.3, color=C[prec], label=f"{prec} AR={AR}")
        s = [r["s0"] for r in rows if r["AR"] == AR and r["p"] != P]; t = [r["t_min"] for r in rows if r["AR"] == AR and r["p"] != P]
        ax.plot(s, t, lw=0.9, ls="--", color=C[prec], alpha=0.7)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sticking probability s0"); ax.set_ylabel("minimum pulse time (s)")
ax.set_title("(a) t_min vs s0 (solid 20 Pa, dashed 14 Pa); shaded = literature range", fontsize=7.5)
ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.26))
ax = axs[1]; M_ = D["D8_map_H2O_AR50"]; ts = np.array(M_["t"]); s0s = np.array(M_["s0"])
B20 = np.clip(np.array(M_["maps"][str(P)]), 0, 1); B14 = np.clip(np.array(M_["maps"][str(PL)]), 0, 1)
cs = ax.contourf(ts, s0s, B20, levels=[0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0], cmap="Oranges", alpha=0.85)
ax.contour(ts, s0s, B20, levels=[0.95], colors=[C["black"]], linewidths=1.4)
ax.contour(ts, s0s, B14, levels=[0.95], colors=[C["black"]], linewidths=1.4, linestyles="--")
lo, hi = PRECURSORS["H2O"]["s0_range"]; ax.axhspan(lo, hi, color="none", ec=C["TMA"], hatch="///", lw=1.0)
r5 = D["D5_recipes"]["50"]["H2O"]
ax.plot(r5["A"]["t_pulse"], PRECURSORS["H2O"]["s0"], "o", color=C["TMA"], ms=6, mec="white", label=f"A nominal-min {r5['A']['t_pulse']:.2f} s")
ax.plot(r5["C"]["t_pulse"], lo, "D", color=C["green"], ms=6, mec="white", label=f"C robust-min {r5['C']['t_pulse']:.2f} s")
ax.plot(r5["B2"]["t_pulse"], PRECURSORS["H2O"]["s0"], "s", color=C["purple"], ms=6, mec="white", label=f"B2 uniform ×{D['K_uniform']:.2f}: {r5['B2']['t_pulse']:.2f} s")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("H2O pulse time (s)"); ax.set_ylabel("H2O sticking probability s0")
ax.set_title("(b) bottom coverage map, H2O, AR=50 (fill: 20 Pa)\n0.95 boundary: solid 20 Pa, dashed 14 Pa; hatched = literature s0", fontsize=7.5)
cb = fig.colorbar(cs, ax=ax, fraction=0.04, pad=0.02); cb.set_label("bottom coverage (20 Pa)", fontsize=7); cb.ax.tick_params(labelsize=6)
ax.legend(fontsize=6, loc="lower right"); fig.tight_layout(); fig.savefig(OUT + "fig5_robust_window.png"); plt.close(fig)

# ---- Fig.6 split pulse ----
fig, ax = plt.subplots(figsize=(4.2, 2.4)); d6 = D["D6_split_pulse"]
ax.bar([str(r["N"]) for r in d6], [r["bottom"] for r in d6], color=C["H2O"], width=0.5)
for i, r in enumerate(d6): ax.text(i, r["bottom"] + 0.004, f"{r['bottom']:.4f}\nwall {r['total_wall']:.2f} s", ha="center", fontsize=6.5)
ax.set_ylim(0.9, 0.99); ax.set_xlabel("number of sub-pulses (equal total exposure)"); ax.set_ylabel("bottom coverage"); ax.set_title("split vs single pulse (H2O, AR 50, worst case)", fontsize=8)
fig.tight_layout(); fig.savefig(OUT + "fig6_split_pulse.png"); plt.close(fig)

# ---- Fig.7 multi-cycle growth ----
CYD = json.load(open(os.path.join(HERE, 'results_cycles_dram.json'))) if os.path.exists(os.path.join(HERE, 'results_cycles_dram.json')) else None
if CY:
    z = np.array(CY["z_over_d"]); R_ = CY["runs"]; FN = CY["families_equal_spec"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8)); axs = axs.ravel(); LF = 7.5
    ax = axs[0]
    for key, lab, col, ls in [("A_worst", "A fixed (d0-sized nominal-min)", C["TMA"], "-"), ("C_worst_fixedgeom", "C fixed, no geometry update", C["green"], ":"), ("C_worst", "C fixed, geometry updated", C["green"], "-"),
                              ("FIX_min", "fixed family min", C["sky"], "-"), ("ADAPT_min", "adaptive family min", C["black"], "-")]:
        y = np.array(R_[key]["thickness_nm"]); ax.plot(z, y, color=col, ls=ls, lw=1.5, label=lab)
    ax.set_xlabel("depth z/d"); ax.set_ylabel("thickness after 100 cycles (nm)"); ax.set_ylim(5, 10.5); ax.set_title("(a) d0 = 100 nm, AR 50, worst case", fontsize=8); ax.legend(fontsize=LF, loc="lower left")
    ax = axs[1]
    for key, lab, col in [("C_worst", "C fixed (d0-sized)", C["green"]), ("FIX_min", "fixed family min", C["sky"]), ("RAMP_min", "ramp family min", C["yellow"]), ("ADAPT_min", "adaptive family min", C["black"])]:
        h = R_[key]["hist"]; ax.plot(h["cycle"], h["bottom_conv_T"], "o-", ms=3, lw=1.2, color=col, label=lab)
    ax.axhline(0.95, color=C["grey"], ls=":", lw=0.9); ax.set_xlabel("cycle"); ax.set_ylabel("bottom TMA conversion per cycle"); ax.set_ylim(0.8, 1.0)
    ax.set_title("(b) per-cycle bottom growth fraction, d0 = 100 nm", fontsize=8); ax.legend(fontsize=LF, loc="lower left")
    ax = axs[2]
    for key, lab, col in [("RAMP_min", "ramp family min", C["yellow"]), ("ADAPT_min", "adaptive family min", C["black"])]:
        h = R_[key]["hist"]; ax.plot(h["cycle"], np.array(h["t_T"]) + np.array(h["t_H"]), "o-", ms=3, lw=1.2, color=col, label=lab)
    ax.axhline(CY["tC"]["TMA"] + CY["tC"]["H2O"], color=C["green"], ls="--", lw=1.0, label="C fixed (d0-sized)")
    ax.axhline(FN["fixed"]["tT"] + FN["fixed"]["tH"], color=C["sky"], ls="--", lw=1.2, label="fixed family min")
    ax.set_xlabel("cycle"); ax.set_ylabel("TMA + H2O pulse time per cycle (s)"); ax.set_title("(c) exposure schedules at equal final spec, d0 = 100 nm", fontsize=8); ax.legend(fontsize=LF, loc="upper left")
    ax = axs[3]
    if CYD:
        zd = np.array(CYD["z_over_d"]); RD = CYD["runs"]; FD = CYD["families_equal_spec"]
        for key, lab, col in [("A_worst", "A fixed (d0-sized)", C["TMA"]), ("C_worst", "C fixed (d0-sized)", C["green"]), ("FIX_min", "fixed family min", C["sky"]),
                              ("RAMP_min", "ramp family min", C["yellow"]), ("ADAPT_min", "adaptive family min", C["black"])]:
            y = np.array(RD[key]["thickness_nm"]); ax.plot(zd, y, color=col, lw=1.5, label=lab)
        ax.set_xlabel("depth z/d"); ax.set_ylabel("thickness after 100 cycles (nm)"); ax.set_ylim(4, 10.5)
        ax.set_title("(d) d0 = 40 nm, AR 40 (diameter 40→20 nm), worst case", fontsize=8); ax.legend(fontsize=LF, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT + "fig7_cycles.png"); plt.close(fig)
# ---- Fig.8 experimental benchmark ----
BM = json.load(open(os.path.join(HERE, 'results_benchmark.json'))) if os.path.exists(os.path.join(HERE, 'results_benchmark.json')) else None
if BM:
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
    ax = axs[0]; cs = BM["A_yim2020"]["cases"]
    for r in cs:
        col = C["TMA"] if r["case"].startswith("D") or r["case"].startswith("B") else (C["H2O"] if r["case"].startswith("E") else C["green"])
        ax.plot(r["PD50_meas_um"], r["PD50_model_um"], "o", color=col, ms=5)
        if not r["case"].startswith("B"):
            ax.annotate(r["case"], (r["PD50_meas_um"], r["PD50_model_um"]), textcoords="offset points", xytext=(5, -7 if r["case"] != "D-500cyc" else 3), fontsize=5.5)
    lim = [80, 480]; ax.plot(lim, lim, "-", color=C["grey"], lw=0.9); ax.fill_between(lim, [0.9 * l for l in lim], [1.1 * l for l in lim], color=C["grey"], alpha=0.15, lw=0)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xticks([100, 200, 300, 400]); ax.set_yticks([100, 200, 300, 400])
    ax.set_xlabel("measured PD50 (µm), Yim 2020"); ax.set_ylabel("model PD50 (µm), no fitting"); ax.set_title("(a) 50% penetration depth (band: ±10%)", fontsize=7.5)
    ax.text(0.03, 0.9, "blue: cycles 250/500/1000\norange: TMA pulse 0.2/0.4 s\ngreen: H = 2 µm", transform=ax.transAxes, fontsize=5.5, va="top")
    ax = axs[1]
    dd = [r for r in cs if r["case"].startswith("D")]
    ax.plot([r["cycles"] for r in dd], [r["PD50_meas_um"] for r in dd], "s", color=C["black"], ms=5, label="measured PD50")
    ax.plot([r["cycles"] for r in dd], [r["PD50_model_um"] for r in dd], "o-", color=C["TMA"], ms=4, lw=1.2, label="model PD50 (narrowing)")
    ax.set_xlabel("ALD cycles"); ax.set_ylabel("PD50 (µm)"); ax.set_ylim(80, 130); ax.set_xticks([250, 500, 1000])
    ax2 = ax.twinx(); ax2.grid(False)
    ax2.plot([r["cycles"] for r in dd], [-r["slope_meas"] for r in dd], "^", color=C["grey"], ms=5, label="measured |slope|")
    ax2.plot([r["cycles"] for r in dd], [-r["slope_model"] for r in dd], "v--", color=C["H2O"], ms=4, lw=1.0, label="model |slope|")
    ax2.set_ylabel("|dθ/dx̃| at PD50", fontsize=7); ax2.set_ylim(0, 0.03); ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=5.3, loc="lower left")
    ax.set_title("(b) effect of channel narrowing vs. cycles", fontsize=7.5)
    ax = axs[2]; dat = json.load(open(os.path.join(HERE, 'data_ylilammi2018_fig6.json'))); b = BM["B_ylilammi2018"]
    ax.plot(dat["x_um"], dat["s_nm"], "o", mfc="none", color=C["H2O"], ms=3.5, label="measured (Ylilammi 2018)")
    ax.plot(b["profile_x_um"], b["profile_s_nm"], "-", color=C["TMA"], lw=1.5, label=f"model, authors' params (rms {b['rms_nm']:.1f} nm)")
    ax.set_xlim(0, 180); ax.set_ylim(0, 60); ax.set_xlabel("distance in channel (µm)"); ax.set_ylabel("Al2O3 thickness (nm)")
    ax.set_title("(c) full profile, 500 cycles, H = 500 nm", fontsize=7.5); ax.legend(fontsize=5.3, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT + "fig8_benchmark.png"); plt.close(fig)
    print("fig8 done")
