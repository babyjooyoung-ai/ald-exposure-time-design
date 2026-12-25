"""run4_cycles.py (v3) — 100-cycle sequential growth with OH/CH3 site balance and per-cycle geometry update.
FINAL SPEC (evaluated on the 100-cycle result, worst case = literature-low s0 and 14 Pa):
    SC = bottom/top thickness >= 0.95   AND   top (monitor) thickness >= 9.5 nm (95 % of the full-saturation 10 nm)
The second condition rejects "uniformly thin" solutions (see report 3.3) — the thickness target itself is set by the
monitor thickness / cycle count in practice.
Schedule FAMILIES are compared at EQUAL final spec: for each family the minimum total pulse time that meets the spec
is found by bisection on the family's single parameter:
    fixed    : k * (end-geometry-sized recipe)        parameter k (scale)
    ramp     : k * t_C * (d0/d_bottom,n)^2            parameter k
    adaptive : re-solve robust minimum every 10 cycles with fresh-surface target c*   parameter c*
Cases: NAND-like d0 = 100 nm, AR 50 ; DRAM-like d0 = 40 nm, AR 40 (CASE=DRAM).  Output: results_cycles[_dram].json"""
import json, numpy as np, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ald_model import *

D = json.load(open(os.path.join(HERE, "results_design.json")))
T = D["T"]; d0 = D["d"]; q = D["q"]; P_NOM = D["p_nom"]; P_LOW = D["p_low"]; SPEC = D["spec"]
CASE = os.environ.get("CASE", "NAND")
s_nom = {p: PRECURSORS[p]["s0"] for p in ["TMA", "H2O"]}; s_low = {p: PRECURSORS[p]["s0_range"][0] for p in ["TMA", "H2O"]}
NCYC = 100; GPC = 0.10e-9; SC_SPEC = 0.95; TOP_SPEC_NM = 9.5; t0 = time.time()
if CASE == "NAND":
    AR = 50
    RB = D["RB_robust"]; tA = dict(TMA=RB["TMA_50"]["tA"], H2O=RB["H2O_50"]["tA"]); tC = dict(TMA=RB["TMA_50"]["tC"], H2O=RB["H2O_50"]["tC"])
    OUTFILE = "results_cycles.json"
else:
    d0 = 40e-9; AR = 40; tA = {}; tC = {}
    for prec in ["TMA", "H2O"]:
        pr = PRECURSORS[prec]
        tA[prec] = HoleALD("cylinder", d0, AR, T, pr["M"], s_nom[prec], q, 300).min_exposure_time(P_NOM, SPEC)
        tC[prec] = HoleALD("cylinder", d0, AR, T, pr["M"], s_low[prec], q, 300).min_exposure_time(P_LOW, SPEC)
    print("DRAM case tA", tA, "tC", tC)
    OUTFILE = "results_cycles_dram.json"
out = dict(case=CASE, d0=d0, AR=AR, n_cycles=NCYC, GPC=GPC, tA=tA, tC=tC, final_spec=dict(SC_min=SC_SPEC, top_min_nm=TOP_SPEC_NM))

def run(tag, sT, sH, p, tT, tH, update=True, schedule=None, quiet=False):
    r = simulate_cycles(NCYC, d0, AR, T, sT, sH, p, p, tT, tH, q, GPC, update_geometry=update, schedule=schedule, record_every=10)
    th = r["thickness"]; h = r["hist"]
    res = dict(tag=tag, top_nm=float(th[0] * 1e9), bottom_nm=float(th[-1] * 1e9), SC=float(th[-1] / th[0]), total_pulse_time=float(r["total_pulse_time"]),
               min_bottom_convT=float(min(h["bottom_conv_T"])), last_bottom_convT=h["bottom_conv_T"][-1],
               d_bottom_final_nm=float(h["d_bottom"][-1] * 1e9), hist=h, thickness_nm=(th * 1e9)[::3].tolist())
    res["pass"] = bool(res["SC"] >= SC_SPEC and res["top_nm"] >= TOP_SPEC_NM)
    if not quiet:
        print(f"{tag:34s} top={res['top_nm']:.2f} bottom={res['bottom_nm']:.2f} SC={res['SC']:.3f} time={res['total_pulse_time']:.2f}s pass={res['pass']} ({time.time()-t0:.0f}s)")
    return res

runs = {}
runs["A_nominal"] = run("A fixed(d0-sized), nominal", s_nom["TMA"], s_nom["H2O"], P_NOM, tA["TMA"], tA["H2O"])
runs["A_worst"] = run("A fixed(d0-sized), worst", s_low["TMA"], s_low["H2O"], P_LOW, tA["TMA"], tA["H2O"])
runs["C_nominal"] = run("C fixed(d0-sized), nominal", s_nom["TMA"], s_nom["H2O"], P_NOM, tC["TMA"], tC["H2O"])
runs["C_worst"] = run("C fixed(d0-sized), worst", s_low["TMA"], s_low["H2O"], P_LOW, tC["TMA"], tC["H2O"])
runs["C_worst_fixedgeom"] = run("C fixed(d0-sized), worst, NO geom upd", s_low["TMA"], s_low["H2O"], P_LOW, tC["TMA"], tC["H2O"], update=False)

if CASE == "NAND":   # V5 site-balance steady-state check (fixed geometry)
    cT = D["D5_recipes"]["50"]["TMA"]["C"]["worst"]; cH = D["D5_recipes"]["50"]["H2O"]["C"]["worst"]
    pred = {k: cT[k] * cH[k] / (cT[k] + cH[k] - cT[k] * cH[k]) for k in ["bottom", "top"]}
    sim = dict(bottom=runs["C_worst_fixedgeom"]["hist"]["bottom_conv_T"][-1], top=runs["C_worst_fixedgeom"]["hist"]["top_conv_T"][-1])
    out["V5_site_balance"] = dict(fresh_cov_T=cT, fresh_cov_H=cH, predicted_growth=pred, simulated_growth_last_cycle=sim, min_approx_bottom=min(cT["bottom"], cH["bottom"]))
    print("V5 site-balance: predicted", pred, "simulated", sim, " min()-approx bottom:", min(cT["bottom"], cH["bottom"]))

# end-geometry-sized recipe (fresh-surface 0.95 at uniform d = d0 - 2*NCYC*GPC): the reference point of the FIXED family
d_end = d0 - 2 * NCYC * GPC; t_end = {}
for prec in ["TMA", "H2O"]:
    m = HoleALD("cylinder", d0, AR, T, PRECURSORS[prec]["M"], s_low[prec], q, 300, d_profile=np.full(300, d_end))
    t_end[prec] = m.min_exposure_time(P_LOW, SPEC)
out["t_end_sized"] = t_end; print("end-geometry-sized pulses:", t_end)
runs["Cend_worst"] = run("C end-sized fixed (k=1), worst", s_low["TMA"], s_low["H2O"], P_LOW, t_end["TMA"], t_end["H2O"])

def ramp_sched(k):
    return lambda n, dprof: (k * tC["TMA"] * (d0 / dprof.min()) ** 2, k * tC["H2O"] * (d0 / dprof.min()) ** 2)
def adaptive_sched(target):
    cache = {}
    def sched(n, dprof):
        blk = (n - 1) // 10
        if blk not in cache:
            tt = {}
            for prec in ["TMA", "H2O"]:
                m = HoleALD("cylinder", d0, AR, T, PRECURSORS[prec]["M"], s_low[prec], q, 300, d_profile=dprof)
                tt[prec] = m.min_exposure_time(P_LOW, target)
            cache[blk] = (tt["TMA"], tt["H2O"])
        return cache[blk]
    return sched
runs["Cramp1_worst"] = run("C ramp (k=1), worst", s_low["TMA"], s_low["H2O"], P_LOW, None, None, schedule=ramp_sched(1.0))
runs["Cadapt95_worst"] = run("C adaptive (c*=0.95), worst", s_low["TMA"], s_low["H2O"], P_LOW, None, None, schedule=adaptive_sched(0.95))
runs["Cadapt97_worst"] = run("C adaptive (c*=0.97), worst", s_low["TMA"], s_low["H2O"], P_LOW, None, None, schedule=adaptive_sched(0.97))

# ---------- FAIR COMPARISON: minimum-time member of each family meeting the final spec (bisection, 7 iterations) ----------
def family_min(name, evaluate, lo, hi, iters=7):
    """evaluate(param) -> run result; spec is monotone in param. Returns the smallest passing param and its run."""
    r_hi = evaluate(hi)
    if not r_hi["pass"]:
        return dict(param=None, note="upper bound fails"), r_hi
    best = (hi, r_hi); trace = []
    for _ in range(iters):
        mid = 0.5 * (lo + hi); r = evaluate(mid); trace.append((mid, r["SC"], r["top_nm"], r["total_pulse_time"], r["pass"]))
        if r["pass"]:
            hi = mid; best = (mid, r)
        else:
            lo = mid
    return dict(param=best[0], trace=trace), best[1]
FAM = {}
print("--- fair comparison at equal final spec ---")
info, r = family_min("fixed", lambda k: run(f"fixed k={k:.3f}", s_low["TMA"], s_low["H2O"], P_LOW, k * t_end["TMA"], k * t_end["H2O"], quiet=True), 0.5, 1.2)
r["tag"] = f"fixed family minimum (k={info['param']:.3f} x end-sized)"; runs["FIX_min"] = r; FAM["fixed"] = dict(info=info, tT=info["param"] * t_end["TMA"], tH=info["param"] * t_end["H2O"], time=r["total_pulse_time"], SC=r["SC"], top=r["top_nm"], bottom=r["bottom_nm"])
print(f"fixed   : k={info['param']:.3f} tT={FAM['fixed']['tT']:.4f} tH={FAM['fixed']['tH']:.4f} time={r['total_pulse_time']:.2f} SC={r['SC']:.4f} top={r['top_nm']:.3f} ({time.time()-t0:.0f}s)")
info, r = family_min("ramp", lambda k: run(f"ramp k={k:.3f}", s_low["TMA"], s_low["H2O"], P_LOW, None, None, schedule=ramp_sched(k), quiet=True), 0.5, 1.2)
r["tag"] = f"ramp family minimum (k={info['param']:.3f})"; runs["RAMP_min"] = r; FAM["ramp"] = dict(info=info, time=r["total_pulse_time"], SC=r["SC"], top=r["top_nm"], bottom=r["bottom_nm"])
print(f"ramp    : k={info['param']:.3f} time={r['total_pulse_time']:.2f} SC={r['SC']:.4f} top={r['top_nm']:.3f} ({time.time()-t0:.0f}s)")
info, r = family_min("adaptive", lambda c: run(f"adaptive c*={c:.4f}", s_low["TMA"], s_low["H2O"], P_LOW, None, None, schedule=adaptive_sched(c), quiet=True), 0.90, 0.995)
r["tag"] = f"adaptive family minimum (c*={info['param']:.4f})"; runs["ADAPT_min"] = r; FAM["adaptive"] = dict(info=info, time=r["total_pulse_time"], SC=r["SC"], top=r["top_nm"], bottom=r["bottom_nm"])
print(f"adaptive: c*={info['param']:.4f} time={r['total_pulse_time']:.2f} SC={r['SC']:.4f} top={r['top_nm']:.3f} ({time.time()-t0:.0f}s)")
out["families_equal_spec"] = FAM
out["z_over_d"] = (np.linspace(0, AR, 300)[::3]).tolist()
out["runs"] = runs
json.dump(out, open(os.path.join(HERE, OUTFILE), "w"), indent=1)
print("done", time.time() - t0)
