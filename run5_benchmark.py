"""run5_benchmark.py — comparison with published PillarHall (lateral HAR) EXPERIMENTS.
A) Yim et al., PCCP 22, 23107 (2020), Table 1: 50%-thickness penetration depth PD50 of Al2O3 (TMA/H2O, 300 C)
   vs. number of cycles (Series D), TMA pulse time (Series E) and channel height (Series C).
   Model parameters taken from the same paper (Fig. 10 caption / Table 2): p_A0 = 65 Pa, q = 3.6e18 m-2,
   gpc_sat = 0.098 nm, c_TMA = 4e-3, T = 573 K, N2 300 Pa (Bosanquet).  NO parameter is fitted to the PD data;
   c is separately identified from the measured front slope (Arts method) for comparison with literature values.
B) Ylilammi et al., JAP 123, 205301 (2018), Fig. 6: full measured thickness profile (digitized), 500 cycles,
   with their Table I parameters (p_A0 = 147 Pa, c = 5.72e-3, q = 5e18 m-2, gpc_sat = 105.6 pm).
Output: results_benchmark.json"""
import json, numpy as np, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ald_model import *

T = 573.15; MA = 0.0749; MB = 0.028; dA = 591e-12; dB = 374e-12; pB = 300.0   # MA, dA, dB, pB exactly as used by Ylilammi 2018 / Yim 2020 (TMA molar mass as quoted there)
D_mol = gas_phase_diffusion(T, MA, MB, dA, dB, pB)
out = dict(T=T, D_mol=D_mol, D_knudsen_500nm=float(2 / 3 * v_th(T, MA) * 500e-9)); t0 = time.time()

def pd50_and_slope(x, s, H):
    """50% penetration depth (m) and slope d(theta)/d(x/H) at PD50 (theta = s/s0)"""
    th = s / s[0]; i = np.where((th[:-1] >= 0.5) & (th[1:] < 0.5))[0][0]
    xp = x[i] + (0.5 - th[i]) * (x[i + 1] - x[i]) / (th[i + 1] - th[i])
    slope = (th[i + 1] - th[i - 1]) / ((x[i + 1] - x[i - 1]) / H)
    return float(xp), float(slope)

# ---------- A) Yim 2020 ----------
Y = dict(p=65.0, q=3.6e18, gpc=0.098e-9, c=4e-3)
cases = [  # (label, H, cycles, t_pulse, measured PD50 um, measured slope)
    ("D-250cyc", 500e-9, 250, 0.1, 115, -0.021), ("D-500cyc", 500e-9, 500, 0.1, 106, -0.019), ("D-1000cyc", 500e-9, 1000, 0.1, 95, -0.010),
    ("E-0.2s", 500e-9, 500, 0.2, 133, -0.014), ("E-0.4s", 500e-9, 500, 0.4, 197, -0.0044),
    ("C-H2000", 2000e-9, 500, 0.1, 375, -0.047), ("B-repro-mean", 500e-9, 500, 0.1, 105.7, -0.018),
]
resA = []
for lab, H, ncyc, tp, meas, mslope in cases:
    L = 8 * meas * 1e-6 if meas > 0 else 1e-3
    L = max(L, 400e-6)
    r = simulate_lhar_cycles(ncyc, H, L, T, Y["c"], Y["p"], tp, Y["q"], Y["gpc"], N=int(L / 1e-6) + 1, D_mol=D_mol, block=5, M=MA)
    xp, sl = pd50_and_slope(r["x"], r["thickness"], H)
    resA.append(dict(case=lab, H_nm=H * 1e9, cycles=ncyc, t_pulse=tp, PD50_meas_um=meas, PD50_model_um=xp * 1e6, err_pct=100 * (xp * 1e6 / meas - 1),
                     slope_meas=mslope, slope_model=sl, S0_nm=float(r["thickness"][0] * 1e9), H_entrance_final_nm=float(r["H_final"][0] * 1e9)))
    print(f"A {lab:12s} PD50 model {xp*1e6:6.1f} um  meas {meas:6.1f}  err {100*(xp*1e6/meas-1):+5.1f}%   slope model {sl:+.4f} meas {mslope:+.4f}  S0={r['thickness'][0]*1e9:.1f} nm ({time.time()-t0:.0f}s)")
out["A_yim2020"] = dict(params=Y, cases=resA)

# block-size check (500 cycles): block 5 vs 1
r1 = simulate_lhar_cycles(500, 500e-9, 400e-6, T, Y["c"], Y["p"], 0.1, Y["q"], Y["gpc"], N=401, D_mol=D_mol, block=1, M=MA)
xp1, _ = pd50_and_slope(r1["x"], r1["thickness"], 500e-9)
out["A_block_check"] = dict(PD50_block1_um=xp1 * 1e6, PD50_block5_um=resA[1]["PD50_model_um"])
print("block check: block1", xp1 * 1e6, "block5", resA[1]["PD50_model_um"])

# one-parameter identification of c from the measured FRONT SLOPE at PD50 (-0.019, Yim 2020 sample 8; Arts 2019 method).
# (PD50 itself is dose-controlled and nearly independent of c in this regime -> see A_sensitivity_PD50 below; a fit of c
#  to PD50 is ill-conditioned, so it is NOT used.)
def slope_of_c(c):
    r = simulate_lhar_cycles(500, 500e-9, 400e-6, T, c, Y["p"], 0.1, Y["q"], Y["gpc"], N=401, D_mol=D_mol, block=5, M=MA)
    return pd50_and_slope(r["x"], r["thickness"], 500e-9)
TARGET_SLOPE = -0.019; lo, hi = np.log(1e-3), np.log(3e-2); hist = []
for _ in range(9):
    mid = 0.5 * (lo + hi); xp, sl = slope_of_c(np.exp(mid)); hist.append(dict(c=float(np.exp(mid)), PD50_um=xp * 1e6, slope=sl))
    if abs(sl) < abs(TARGET_SLOPE): lo = mid
    else: hi = mid
c_fit = float(np.exp(0.5 * (lo + hi))); xp, sl = slope_of_c(c_fit)
out["A_c_fit_slope"] = dict(target_slope=TARGET_SLOPE, c_fit=c_fit, PD50_um=xp * 1e6, slope=sl, history=hist,
                            literature=dict(Yim2020_slope_method=4e-3, Yim2020_simulation_input=1.2e-2, Ylilammi2018_fit_147Pa=5.72e-3, Arts2019_220C=[0.5e-3, 2e-3]),
                            note="c identified from the cumulative 500-cycle front slope with the narrowing model")
print("c fitted to front slope -0.019:", c_fit, "PD50", xp * 1e6, "slope", sl)

# sensitivity of predicted PD50 (500 cyc) to c and q (each +-50%)
sens = {}
for k, mult in [("c", 0.5), ("c", 2.0), ("q", 0.8), ("q", 1.25), ("p", 0.7), ("p", 1.3)]:
    pp = dict(Y); pp[k] = Y[k] * mult
    r = simulate_lhar_cycles(500, 500e-9, 400e-6, T, pp["c"], pp["p"], 0.1, pp["q"], Y["gpc"], N=401, D_mol=D_mol, block=5, M=MA)
    sens[f"{k}x{mult}"] = pd50_and_slope(r["x"], r["thickness"], 500e-9)[0] * 1e6
out["A_sensitivity_PD50"] = sens; print("sensitivity", {k: round(v, 1) for k, v in sens.items()})

# ---------- B) Ylilammi 2018 Fig. 6 ----------
dat = json.load(open(os.path.join(HERE, "data_ylilammi2018_fig6.json")))
xm = np.array(dat["x_um"]); sm = np.array(dat["s_nm"])
YL = dict(p=147.0, c=5.72e-3, q=5.0e18, gpc=105.6e-12)
r = simulate_lhar_cycles(500, 500e-9, 400e-6, T, YL["c"], YL["p"], 0.1, YL["q"], YL["gpc"], N=401, D_mol=D_mol, block=5, M=MA)
x = r["x"] * 1e6; s = r["thickness"] * 1e9
s_at = np.interp(xm, x, s)
rms = float(np.sqrt(np.mean((s_at - sm) ** 2)))
xp_m, sl_m = pd50_and_slope(r["x"], r["thickness"], 500e-9)
out["B_ylilammi2018"] = dict(params=YL, rms_nm=rms, rms_nm_reported_by_authors=0.974, PD50_model_um=xp_m * 1e6, PD50_meas_um=dat["PD50_um"],
                            S0_model_nm=float(s[0]), S0_meas_nm=float(sm[0]), profile_x_um=x[::4].tolist(), profile_s_nm=s[::4].tolist())
print(f"B Ylilammi: rms {rms:.2f} nm (authors' fit 0.97 nm), PD50 model {xp_m*1e6:.1f} vs meas {dat['PD50_um']}, S0 {s[0]:.1f} vs {sm[0]:.1f}")
# also with Yim's parameter set (different p_A0/q/c assumptions) to show parameter-set dependence
r2 = simulate_lhar_cycles(500, 500e-9, 400e-6, T, Y["c"], Y["p"], 0.1, Y["q"], Y["gpc"], N=401, D_mol=D_mol, block=5, M=MA)
xp2, _ = pd50_and_slope(r2["x"], r2["thickness"], 500e-9)
out["B_with_yim_params"] = dict(PD50_model_um=xp2 * 1e6, rms_nm=float(np.sqrt(np.mean((np.interp(xm, r2["x"] * 1e6, r2["thickness"] * 1e9) - sm) ** 2))))
print("B with Yim params: PD50", xp2 * 1e6)
json.dump(out, open(os.path.join(HERE, "results_benchmark.json"), "w"), indent=1)
print("done", time.time() - t0)
