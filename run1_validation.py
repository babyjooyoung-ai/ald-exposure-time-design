"""Validation of the diffusion-reaction implementation against published results.
V1: Arts et al. (2019) slab-geometry relation  s0 = 13.9 * (slope of coverage front at 50%, per z/H)^2
V2: Gordon et al. (2003) analytic minimum exposure for cylindrical holes (s0 = 1 transport limit)
V3: Ylilammi (2018) scaling: half-coverage penetration depth ~ sqrt(exposure) in diffusion-limited regime
"""
import json, numpy as np, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ald_model import *
out = {}

# ---------- V1: Arts slope relation (slab, PillarHall) ----------
res = []
for s0 in [2e-3, 1e-2, 5e-2]:
    m = HoleALD(geometry="slab", d=500e-9, AR=600, T=523.15, M=0.1, s0=s0, q=4e18, N=600)
    r = m.pulse(100.0, 0.1)
    c = r["coverage"]; x = m.z / m.d0          # distance / cavity height
    # slope at half coverage (coverage decreasing with x)
    i = np.where((c[:-1] > 0.5) & (c[1:] <= 0.5))[0]
    if len(i):
        i = i[0]
        slope = (c[i + 1] - c[i - 1]) / (x[i + 1] - x[i - 1])
        s0_out = 13.9 * slope ** 2
        x_half = np.interp(0.5, c[::-1], x[::-1])
        res.append(dict(s0_in=s0, s0_out=float(s0_out), ratio=float(s0_out / s0), x_half=float(x_half)))
        print(f"V1 slab s0_in={s0:.1e} s0_out={s0_out:.2e} ratio={s0_out/s0:.2f} half-depth={x_half:.0f} H")
out["V1_arts_slope"] = res

# ---------- V2: Gordon minimum exposure (cylinder, s0=1) ----------
res = []
for AR in [10, 20, 50, 100]:
    m = HoleALD(geometry="cylinder", d=100e-9, AR=AR, T=T_DEFAULT, M=PRECURSORS["TMA"]["M"], s0=1.0, q=4e18, N=300)
    p = 20.0
    t95 = m.min_exposure_time(p, target=0.95, t_lo=1e-6, t_hi=10.0, tol=0.01)
    t99 = m.min_exposure_time(p, target=0.99, t_lo=1e-6, t_hi=10.0, tol=0.01)
    Eg = gordon_min_exposure(4e18, T_DEFAULT, PRECURSORS["TMA"]["M"], AR)
    res.append(dict(AR=AR, E95=float(p * t95), E99=float(p * t99), E_gordon=float(Eg),
                    ratio95=float(p * t95 / Eg), ratio99=float(p * t99 / Eg)))
    print(f"V2 AR={AR}: E95={p*t95:.3g} Pa.s  E99={p*t99:.3g}  Gordon={Eg:.3g}  ratio95={p*t95/Eg:.2f} ratio99={p*t99/Eg:.2f}")
out["V2_gordon"] = res

# ---------- V3: sqrt(exposure) scaling of penetration depth ----------
m = HoleALD(geometry="cylinder", d=100e-9, AR=400, T=T_DEFAULT, M=PRECURSORS["TMA"]["M"], s0=1e-3, q=4e18, N=800)
res = []
for t in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
    c = m.coverage_profile(20.0, t)
    x = m.z / m.d0
    xh = float(np.interp(0.5, c[::-1], x[::-1])) if c[-1] < 0.5 else np.nan
    res.append(dict(t=t, exposure=20 * t, x_half=xh))
    print(f"V3 t={t}: half-coverage depth = {xh:.1f} d")
xs = np.array([r["x_half"] for r in res]); ts = np.array([r["exposure"] for r in res])
ok = ~np.isnan(xs)
slope_all = np.polyfit(np.log(ts[ok]), np.log(xs[ok]), 1)[0]
late = ok & (ts >= 2.0)          # front-formed regime: exposure >= 2 Pa.s (t >= 0.1 s), last 4 points
slope_late = np.polyfit(np.log(ts[late]), np.log(xs[late]), 1)[0]
print(f"V3 log-log slope: all 6 points {slope_all:.3f}; front-formed (E>=2 Pa.s, 4 points) {slope_late:.3f} (theory 0.5)")
out["V3_scaling"] = dict(points=res, loglog_slope_all=float(slope_all), loglog_slope_late=float(slope_late), late_criterion="exposure >= 2 Pa.s")

# ---------- V4: reaction-limited (planar) limit at low AR ----------
res = []
for prec in ["TMA", "H2O"]:
    pr = PRECURSORS[prec]
    for AR in [1, 3, 10]:
        m = HoleALD(geometry="cylinder", d=100e-9, AR=AR, T=T_DEFAULT, M=pr["M"], s0=pr["s0"], q=4e18, N=200)
        tmin = m.min_exposure_time(20.0, 0.95, tol=0.005)
        t95 = planar_t95(4e18, 20.0, T_DEFAULT, pr["M"], pr["s0"])
        res.append(dict(prec=prec, AR=AR, t_min=tmin, t95_planar=float(t95), ratio=float(tmin / t95)))
        print(f"V4 {prec} AR={AR}: t_min={tmin:.4f}s planar t95={t95:.4f}s ratio={tmin/t95:.3f}")
out["V4_planar_limit"] = res

json.dump(out, open("" + os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_validation.json') + "", "w"), indent=1)
