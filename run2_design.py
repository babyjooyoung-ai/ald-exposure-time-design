"""run2_design.py (v2) — half-cycle design study.
D0 pitfall (ratio-only vs bottom criterion), D1 t_min vs AR, D2 pressure-time equivalence, D3 profiles,
D4 s0/pressure sensitivity, RB robust per-AR margins, D5 recipe comparison (A, B1, B2, C), D6 split pulse, D8 spec map.
All results -> results_design.json (paths relative to this file)."""
import json, numpy as np, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ald_model import *

T = T_DEFAULT; d = 100e-9; q = 4e18; P_NOM = 20.0; P_LOW = 0.7 * P_NOM; SPEC = 0.95
out = dict(T=T, d=d, q=q, p_nom=P_NOM, p_low=P_LOW, spec=SPEC, criterion="bottom coverage >= spec (implies step coverage >= spec)")
t0 = time.time()
def model(prec, AR, s0=None, N=300):
    pr = PRECURSORS[prec]
    return HoleALD("cylinder", d, AR, T, pr["M"], pr["s0"] if s0 is None else s0, q, N)

# D0 pitfall
D0 = []
for AR in [10, 50]:
    m = model("H2O", AR)
    tr = m.min_exposure_time(P_NOM, SPEC, metric="ratio"); tb = m.min_exposure_time(P_NOM, SPEC)
    c = m.coverage_profile(P_NOM, tr)
    D0.append(dict(AR=AR, t_ratio_only=tr, bottom_cov_at_that_t=float(c[-1]), top_cov=float(c[0]), t_bottom=tb))
    print(f"D0 AR={AR}: ratio-only t={tr:.4f}s (bottom {c[-1]:.3f}, top {c[0]:.3f}); bottom-criterion t={tb:.4f}s")
out["D0_pitfall"] = D0

# D1 t_min vs AR (nominal) + planar limits
D1 = []
for AR in [10, 20, 50, 100]:
    row = dict(AR=AR)
    for prec in ["TMA", "H2O"]:
        m = model(prec, AR); pr = PRECURSORS[prec]
        tmin = m.min_exposure_time(P_NOM, SPEC)
        row[prec] = dict(t_min=tmin, alpha=m.alpha, tau_planar=planar_time_constant(q, P_NOM, T, pr["M"], pr["s0"]),
                         t95_planar=planar_t95(q, P_NOM, T, pr["M"], pr["s0"]), exposure=P_NOM * tmin)
        print(f"D1 AR={AR} {prec}: t_min={tmin:.4f}s alpha={m.alpha:.2f} planar t95={row[prec]['t95_planar']:.4f}s")
    D1.append(row)
out["D1_tmin_vs_AR"] = D1

# D2 pressure-time equivalence
D2 = []; m = model("TMA", 50)
for p in [5.0, 20.0, 80.0]:
    tmin = m.min_exposure_time(p, SPEC, t_lo=1e-5); D2.append(dict(p=p, t_min=tmin, exposure=p * tmin))
    print(f"D2 p={p}: t_min={tmin:.4f} E={p*tmin:.4f}")
out["D2_pressure_time"] = D2

# D3 profiles AR=50
D3 = {}
for prec in ["TMA", "H2O"]:
    m = model(prec, 50); prof = {str(t): m.coverage_profile(P_NOM, t).tolist() for t in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]}
    D3[prec] = dict(z_over_d=(m.z / d).tolist(), profiles=prof)
out["D3_profiles_AR50"] = D3

# D4 sensitivity to s0 and pressure
D4 = {}
for prec in ["TMA", "H2O"]:
    lo, hi = PRECURSORS[prec]["s0_range"]; s0_grid = np.geomspace(lo / 2, hi * 2, 9); rows = []
    for AR in [20, 50, 100]:
        for s0 in s0_grid:
            m = model(prec, AR, s0=s0)
            for p in [P_NOM, P_LOW]:
                rows.append(dict(AR=AR, s0=float(s0), p=p, t_min=m.min_exposure_time(p, SPEC, t_hi=200)))
        print(f"D4 {prec} AR={AR} ({time.time()-t0:.0f}s)")
    D4[prec] = dict(s0_grid=s0_grid.tolist(), rows=rows)
out["D4_sensitivity"] = D4

# RB robust margins per AR (worst point: s0 lower bound, p_low)
RB = {}
for prec in ["TMA", "H2O"]:
    pr = PRECURSORS[prec]
    for AR in [20, 50, 100]:
        m_nom = model(prec, AR); m_w = model(prec, AR, s0=pr["s0_range"][0])
        tA = m_nom.min_exposure_time(P_NOM, SPEC); tC = m_w.min_exposure_time(P_LOW, SPEC)
        cA = m_w.coverage_profile(P_LOW, tA)
        RB[f"{prec}_{AR}"] = dict(prec=prec, AR=AR, tA=tA, tC=tC, margin=tC / tA, A_worst_bottom=float(cA[-1]), A_worst_SC=float(cA[-1] / cA[0]))
        print(f"RB {prec} AR={AR}: tA={tA:.3f} tC={tC:.3f} margin={tC/tA:.2f} A@worst bottom={cA[-1]:.3f}")
out["RB_robust"] = RB
K_UNIFORM = max(v["margin"] for v in RB.values())      # single safety factor calibrated on the most sensitive case
out["K_uniform"] = K_UNIFORM
print("uniform safety factor (max over cases) =", round(K_UNIFORM, 3))

# D5 recipe comparison, all AR: A nominal-min, B1 5x (hypothetical over-dose), B2 uniform factor, C case-specific robust
D5 = {}
for AR in [20, 50, 100]:
    D5[str(AR)] = {}
    for prec in ["TMA", "H2O"]:
        pr = PRECURSORS[prec]; r = RB[f"{prec}_{AR}"]
        m_nom = model(prec, AR); m_w = model(prec, AR, s0=pr["s0_range"][0])
        recipes = dict(A=r["tA"], B1=5 * r["tA"], B2=K_UNIFORM * r["tA"], C=r["tC"])
        ev = {}
        for k, t in recipes.items():
            e = dict(t_pulse=t)
            for tag, (mm, p) in dict(nominal=(m_nom, P_NOM), worst=(m_w, P_LOW)).items():
                c = mm.coverage_profile(p, t); e[tag] = dict(bottom=float(c[-1]), top=float(c[0]), SC=float(c[-1] / c[0]))
            ev[k] = e
        D5[str(AR)][prec] = ev
    tot = {k: sum(D5[str(AR)][p][k]["t_pulse"] for p in ["TMA", "H2O"]) for k in ["A", "B1", "B2", "C"]}
    D5[str(AR)]["total_pulse"] = tot
    print(f"D5 AR={AR} total pulse: " + ", ".join(f"{k}={v:.3f}" for k, v in tot.items()))
out["D5_recipes"] = D5

# D6 split pulse (H2O AR50 worst, C exposure)
D6 = []; m = model("H2O", 50, s0=PRECURSORS["H2O"]["s0_range"][0]); t_total = RB["H2O_50"]["tC"]
for Np in [1, 2, 4, 8]:
    tp = t_total / Np; sched = []; tc = 0.0
    for i in range(Np):
        sched.append((tc, tc + tp, P_LOW)); tc += tp
        if i < Np - 1: sched.append((tc, tc + tp, 0.0)); tc += tp
    c = m.pulse(P_LOW, None, schedule=sched)["coverage"]
    D6.append(dict(N=Np, t_pulse_each=tp, total_wall=tc, bottom=float(c[-1]), SC=float(c[-1] / c[0])))
    print(f"D6 N={Np}: bottom={c[-1]:.4f} wall={tc:.3f}")
out["D6_split_pulse"] = D6

# D8 spec map H2O AR50 at 20 Pa and 14 Pa
ts = np.geomspace(0.05, 20, 25); s0s = np.geomspace(3e-5, 6e-4, 21)
maps = {}
for p in [P_NOM, P_LOW]:
    B = np.zeros((len(s0s), len(ts)))
    for i, s0 in enumerate(s0s):
        mm = model("H2O", 50, s0=s0)
        for j, t in enumerate(ts):
            B[i, j] = mm.bottom_coverage(p, t)
    maps[str(p)] = B.tolist(); print(f"D8 map p={p} done ({time.time()-t0:.0f}s)")
out["D8_map_H2O_AR50"] = dict(t=ts.tolist(), s0=s0s.tolist(), maps=maps)

json.dump(out, open(os.path.join(HERE, "results_design.json"), "w"), indent=1)
print("total", time.time() - t0)
