"""run0_convergence.py — grid and tolerance convergence check for the minimum pulse time (AR 50, both precursors).
Output: results_convergence.json"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ald_model import *
out = []
for prec in ["TMA", "H2O"]:
    pr = PRECURSORS[prec]; ref = None
    for N in [100, 150, 300, 600]:
        m = HoleALD("cylinder", 100e-9, 50, T_DEFAULT, pr["M"], pr["s0"], 4e18, N)
        t = m.min_exposure_time(20.0, 0.95, tol=0.002)
        c = m.bottom_coverage(20.0, 0.2)
        ref = ref or t
        out.append(dict(prec=prec, N=N, t_min=t, bottom_cov_at_0p2s=c, rel_diff_vs_N100=(t - ref) / ref))
        print(f"{prec} N={N}: t_min={t:.5f} s  bottom cov(0.2 s)={c:.5f}")
# narrowed DRAM-like hole after 100 cycles: d = 20 nm, L = 1.6 um (AR 80), worst-case s0, 14 Pa
for prec in ["TMA", "H2O"]:
    pr = PRECURSORS[prec]; ref = None
    for N in [100, 300, 600]:
        m = HoleALD("cylinder", 20e-9, 80, T_DEFAULT, pr["M"], pr["s0_range"][0], 4e18, N)
        t = m.min_exposure_time(14.0, 0.95, tol=0.002); c = m.bottom_coverage(14.0, 0.5)
        ref = ref or t
        out.append(dict(prec=prec, case="narrowed d=20nm AR80 worst", N=N, t_min=t, bottom_cov_at_0p5s=c, rel_diff_vs_N100=(t - ref) / ref))
        print(f"narrowed {prec} N={N}: t_min={t:.5f} s  bottom cov(0.5 s)={c:.5f}")
json.dump(out, open(os.path.join(HERE, "results_convergence.json"), "w"), indent=1)
