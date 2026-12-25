"""
ald_model.py  (v2)
1-D diffusion–reaction model for ALD conformality in a high-aspect-ratio hole, with
  * cylindrical hole (variable local diameter d(z) allowed) or slab (PillarHall) geometry
  * irreversible Langmuir adsorption (self-limiting half-reaction)
  * sequential multi-cycle growth with OH/CH3 site balance and per-cycle geometry update

Governing equations (free-molecular / Knudsen regime):
    dn/dt   = (1/A) d/dz( A D_K dn/dz ) - (S/V) (v/4) s0 theta n
    dtheta/dt = -(v/4) s0 theta n / q          theta = fraction of FREE (reactive) sites
    n(0,t) = p/(kB T) ;  bottom z=L : -D_K dn/dz = (v/4) s0 theta n   (adsorbing wall)
Cylinder: S/V = 4/d(z), D_K = v d(z)/3, A = pi d^2/4.   Slab of gap H: S/V = 2/H, D_K = 2 v H / 3.

References: Gordon 2003 (CVD 9,73); Yanguas-Gil & Elam 2012 (CVD 18,46); Ylilammi 2018 (JAP 123,205301);
Arts 2019 (JVSTA 37,030908; MATLAB model github.com/Aalto-Puurunen/drm-ald-arts).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags

kB = 1.380649e-23
NA = 6.02214076e23
R = 8.314462618

# sticking probabilities from Arts et al. 2019 (substrate ~220 C); nominal = geometric-ish mid values
PRECURSORS = {
    "TMA": dict(M=0.07209, s0=1.0e-3, s0_range=(0.5e-3, 2.0e-3)),
    "H2O": dict(M=0.018015, s0=1.2e-4, s0_range=(0.8e-4, 2.0e-4)),
}
T_DEFAULT = 493.15   # K (220 C) — consistent with the temperature of the s0 data


def v_th(T, M):
    return np.sqrt(8 * R * T / (np.pi * M))


def impingement_flux(p, T, M):
    m = M / NA
    return p / np.sqrt(2 * np.pi * m * kB * T)


def planar_time_constant(q, p, T, M, s0):
    """tau = q/(s0*Phi): time constant of planar (AR=0) saturation, coverage = 1-exp(-t/tau)"""
    return q / (s0 * impingement_flux(p, T, M))


def planar_t95(q, p, T, M, s0):
    """time for a planar surface to reach 95% coverage = -ln(0.05) * tau"""
    return -np.log(0.05) * planar_time_constant(q, p, T, M, s0)


def gordon_min_exposure(q, T, M, AR):
    """Gordon 2003 minimum exposure (Pa*s), cylindrical hole, s0 = 1 (transport limit)"""
    m = M / NA
    return q * np.sqrt(2 * np.pi * m * kB * T) * (1 + 19.0 / 4.0 * AR + 1.5 * AR ** 2)


class HoleALD:
    def __init__(self, geometry="cylinder", d=100e-9, AR=50, T=T_DEFAULT, M=0.07209, s0=1e-3,
                 q=4e18, N=300, d_profile=None, D_mol=None):
        """D_mol: optional gas-phase (molecular) diffusion coefficient (m2/s) -> Bosanquet 1/D = 1/D_K + 1/D_mol"""
        self.geometry, self.d0, self.AR, self.T, self.M, self.s0, self.q, self.N = geometry, d, AR, T, M, s0, q, N
        self.D_mol = D_mol
        self.L = d * AR
        self.v = v_th(T, M)
        self.z = np.linspace(0, self.L, N)
        self.dz = self.z[1] - self.z[0]
        self.k_ads = 0.25 * self.v * s0
        self.set_geometry(d_profile)

    def set_geometry(self, d_profile=None):
        """d_profile: array (N,) of local diameter (cylinder only). None -> uniform d0."""
        N = self.N
        if self.geometry == "cylinder":
            dloc = np.full(N, self.d0) if d_profile is None else np.asarray(d_profile, float)
            if np.any(dloc <= 0):
                raise ValueError("hole closed (d<=0)")
            self.dloc = dloc
            self.SV = 4.0 / dloc
            self.D = self.v * dloc / 3.0
            self.A = np.pi * dloc ** 2 / 4.0
        elif self.geometry == "slab":       # gap height H(z), width W >> H; A per unit width = H
            Hloc = np.full(N, self.d0) if d_profile is None else np.asarray(d_profile, float)
            if np.any(Hloc <= 0):
                raise ValueError("channel closed (H<=0)")
            self.dloc = Hloc
            self.SV = 2.0 / Hloc
            self.D = 2.0 / 3.0 * self.v * Hloc
            self.A = Hloc.copy()
        else:
            raise ValueError(self.geometry)
        if self.D_mol is not None:           # Bosanquet interpolation (transition regime)
            self.D = 1.0 / (1.0 / self.D + 1.0 / self.D_mol)
        AD = self.A * self.D
        self.ADf = 0.5 * (AD[1:] + AD[:-1])          # face values
        self.alpha = float(np.mean(self.SV * self.k_ads * self.L ** 2 / self.D))   # Thiele-type modulus

    # ---- RHS (n normalized by n_ref) ----
    def rhs(self, t, y, n0_of_t, n_ref):
        N = self.N
        n, th = y[:N], y[N:]
        n0 = n0_of_t(t)
        flux = self.ADf * (n[1:] - n[:-1]) / self.dz          # A D dn/dz at faces
        div = np.empty(N)
        div[1:-1] = (flux[1:] - flux[:-1]) / (self.dz * self.A[1:-1])
        div[0] = 0.0
        # bottom: adsorbing wall via ghost node
        fb = self.k_ads * th[-1] * n[-1]
        ghost = n[-2] - 2 * self.dz * fb / self.D[-1]
        div[-1] = self.D[-1] * (ghost - 2 * n[-1] + n[-2]) / self.dz ** 2
        dn = div - self.SV * self.k_ads * th * n
        dn[0] = (n0 - n[0]) * 1e8
        dth = -self.k_ads * th * n * n_ref / self.q
        return np.concatenate([dn, dth])

    def jac_sparsity(self):
        N = self.N
        S = diags([np.ones(2 * N), np.ones(2 * N - 1), np.ones(2 * N - 1)], [0, 1, -1]).tolil()
        for i in range(N):
            S[i, N + i] = 1; S[N + i, i] = 1; S[N + i, N + i] = 1
        return S.tocsr()

    def pulse(self, p, t_pulse, theta0=None, n_init=None, schedule=None):
        """One exposure. theta0: initial FREE-site fraction profile (default 1). Returns dict."""
        if schedule is None:
            n_ref = p / (kB * self.T); n0_of_t = (lambda t: 1.0); t_end = t_pulse
        else:
            t_end = schedule[-1][1]
            n_ref = max(pp for (_, _, pp) in schedule) / (kB * self.T)
            def n0_of_t(t):
                for (a, b, pp) in schedule:
                    if a <= t < b:
                        return pp / (kB * self.T) / n_ref
                return 0.0
        th0 = np.ones(self.N) if theta0 is None else np.asarray(theta0, float).copy()
        nn0 = np.zeros(self.N) if n_init is None else np.asarray(n_init, float) / n_ref
        sol = solve_ivp(self.rhs, (0, t_end), np.concatenate([nn0, th0]), args=(n0_of_t, n_ref),
                        method="BDF", jac_sparsity=self.jac_sparsity(), rtol=1e-6, atol=1e-8, max_step=t_end / 50)
        if not sol.success:
            raise RuntimeError("solve_ivp failed: " + sol.message)
        th = np.clip(sol.y[self.N:, -1], 0.0, None)
        return dict(z=self.z, n=sol.y[:self.N, -1] * n_ref, theta=th, coverage=th0 - th, theta0=th0)

    # ---- metrics ----
    def coverage_profile(self, p, t_pulse, **kw):
        return self.pulse(p, t_pulse, **kw)["coverage"]

    def bottom_coverage(self, p, t_pulse, **kw):
        return float(self.coverage_profile(p, t_pulse, **kw)[-1])

    def step_coverage(self, p, t_pulse, **kw):
        c = self.coverage_profile(p, t_pulse, **kw)
        return float(c[-1] / max(c[0], 1e-12))

    def min_exposure_time(self, p, target=0.95, t_lo=1e-4, t_hi=100.0, tol=0.01, metric="bottom"):
        """log-bisection on pulse time until metric >= target.
        metric='bottom': absolute bottom coverage (design criterion; implies step coverage >= target)
        metric='ratio' : bottom/top ratio only (shown in the report to be an insufficient criterion)"""
        f = (lambda t: self.step_coverage(p, t) - target) if metric == "ratio" else (lambda t: self.bottom_coverage(p, t) - target)
        if f(t_hi) < 0:
            return np.inf
        if f(t_lo) > 0:
            return t_lo
        lo, hi = np.log(t_lo), np.log(t_hi)
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if f(np.exp(mid)) > 0:
                hi = mid
            else:
                lo = mid
        return float(np.exp(hi))


# ---------------------------------------------------------------------------
# Sequential multi-cycle growth with site balance and geometry update
# ---------------------------------------------------------------------------
def simulate_cycles(n_cycles, d0, AR, T, s0_T, s0_H, p_T, p_H, t_T, t_H, q=4e18, GPC=0.10e-9,
                    N=300, update_geometry=True, schedule=None, record_every=10):
    """
    Surface sites at each depth are either OH (reactive to TMA) or CH3 (reactive to H2O).
    Each half-cycle is solved with the current free-site fraction as initial condition, so the
    consumption of precursor and the penetration depth respond to the actual site availability.
    Growth per cycle at depth z = fraction of sites converted OH->CH3 (Al atoms added) x GPC.
    Geometry: local diameter d(z) = d0 - 2*thickness(z) (updated each cycle when update_geometry).
    schedule(k, d_profile) -> (t_T, t_H) optional per-cycle pulse-time function (for ramp designs).
    Returns dict with thickness profile (m), per-cycle bottom conversion, etc.
    """
    mT = HoleALD("cylinder", d0, AR, T, PRECURSORS["TMA"]["M"], s0_T, q, N)
    mH = HoleALD("cylinder", d0, AR, T, PRECURSORS["H2O"]["M"], s0_H, q, N)
    x_OH = np.ones(N)                 # start: fully hydroxylated surface
    thick = np.zeros(N)
    hist = dict(cycle=[], bottom_conv_T=[], bottom_conv_H=[], top_conv_T=[], d_bottom=[], t_T=[], t_H=[], thick_bottom=[], thick_top=[])
    total_pulse_time = 0.0          # exact sum of (t_T + t_H) over ALL cycles (independent of record_every)
    for k in range(1, n_cycles + 1):
        if update_geometry:
            dloc = d0 - 2 * thick
            mT.set_geometry(dloc); mH.set_geometry(dloc)
        tT, tH = (t_T, t_H) if schedule is None else schedule(k, d0 - 2 * thick)
        total_pulse_time += tT + tH
        rT = mT.pulse(p_T, tT, theta0=x_OH)
        conv_T = x_OH - rT["theta"]                  # OH -> CH3
        x_CH3 = 1.0 - x_OH + conv_T
        x_OH = x_OH - conv_T
        rH = mH.pulse(p_H, tH, theta0=x_CH3)
        conv_H = x_CH3 - rH["theta"]                 # CH3 -> OH
        x_OH = x_OH + conv_H
        thick = thick + GPC * conv_T
        if k % record_every == 0 or k == 1 or k == n_cycles:
            hist["cycle"].append(k); hist["bottom_conv_T"].append(float(conv_T[-1])); hist["bottom_conv_H"].append(float(conv_H[-1]))
            hist["top_conv_T"].append(float(conv_T[0])); hist["d_bottom"].append(float(d0 - 2 * thick[-1]))
            hist["t_T"].append(float(tT)); hist["t_H"].append(float(tH)); hist["thick_bottom"].append(float(thick[-1])); hist["thick_top"].append(float(thick[0]))
    return dict(z=mT.z, thickness=thick, x_OH=x_OH, hist=hist, total_pulse_time=total_pulse_time)


def gas_phase_diffusion(T, MA, MB, dA, dB, pB):
    """Hard-sphere gas-phase diffusion coefficient of A in carrier B (Ylilammi 2018, eqs. 1-3).
    z_A = (pi/4)(dA+dB)^2 sqrt(8RT/pi (1/MA+1/MB)) * pB/(kB T);  D_A = (3 pi/16) v_A^2 / z_A"""
    nB = pB / (kB * T)
    zA = (np.pi / 4) * (dA + dB) ** 2 * np.sqrt(8 * R * T / np.pi * (1 / MA + 1 / MB)) * nB
    vA = v_th(T, MA)
    return (3 * np.pi / 16) * vA ** 2 / zA


def simulate_lhar_cycles(n_cycles, H0, L, T, s0, p, t_pulse, q, gpc, N=400, D_mol=None, block=1, fresh_each_cycle=True, M=0.07209):
    """Metal-precursor-limited multi-cycle growth in a lateral HAR (slab) channel with gap narrowing,
    as in Ylilammi 2018 (H2O half-cycle assumed saturating). Geometry updated every `block` cycles
    (block>1 applies block*growth per update). Returns thickness profile s(x) (m) and coverage of last pulse."""
    AR = L / H0
    m = HoleALD("slab", H0, AR, T, M, s0, q, N, D_mol=D_mol)   # M: molar mass of the metal precursor (kg/mol)
    thick = np.zeros(N); done = 0; cov = None
    while done < n_cycles:
        nb = min(block, n_cycles - done)
        m.set_geometry(H0 - 2 * thick)
        cov = m.coverage_profile(p, t_pulse)
        thick = thick + nb * gpc * cov
        done += nb
    return dict(x=m.z, thickness=thick, coverage=cov, H_final=H0 - 2 * thick)
