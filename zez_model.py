"""Core model for the Dutch calibration.

Implements Sections 3-5 of the paper for a duopoly:
  * exact disc geometry (zez_geometry.py);
  * the full stage-2 action set: in-zone architecture D / E / S / X and
    out-of-zone technology D / E;
  * stage-3 citywide pricing with split in-zone and out-of-zone choice
    sets after exit (multinomial or nested logit);
  * welfare, emissions, fee revenue.

Units.  All payoffs are normalised by the daily citywide parcel
potential (Lambda-bar = 1): profits, consumer surplus and welfare are in
euro per potential citywide parcel per day; costs and prices in euro per
parcel; distances in km; vehicle-kilometres in km per potential parcel.
"""
from dataclasses import dataclass, replace, field
import numpy as np
import zez_geometry as G

PI = np.pi


@dataclass(frozen=True)
class Params:
    # --- demand (Molin et al. 2022, ACM, CBS) ---
    beta: float = 0.84            # 1/EUR, age-adjusted price slope
    s_target: tuple = (0.47, 0.34)  # baseline carrier shares (pickup 0.19)
    mu: float = 1.0               # nesting parameter (1 = multinomial logit)
    # --- city ---
    Rbar: float = 5.0             # km
    LAM: float = 611e6 / 365 / 17.9e6 * 672330   # parcels/day
    rho: tuple = (8.0, 10.0)      # depot distances from the centre, km
    # --- routing ---
    k: float = 0.57
    kap: float = 1.15             # van circuity
    kapB: float = 1.0             # bike circuity
    # --- vehicle costs (Estrada & Roca-Riu 2017, Appendix) ---
    ct_D: float = 23.49
    cd_D: float = 0.280
    ct_E: float = 22.14
    cd_E: float = 0.032
    ct_B: float = 15.54
    cd_B: float = 0.015
    v_loc: float = 20.0           # km/h local
    v_lh: float = 60.0            # km/h line-haul
    stem_mode: str = "twoleg"     # depot stems: 'twoleg' (line-haul speed
                                  # outside the city disc, local speed
                                  # inside), 'lh' or 'loc' throughout
    wage_scale: float = 1.0       # multiplies all time costs
    stop_h: float = 2 / 60        # h per stop (Kin & Quak 2025, B2C)
    unload_h: float = 0.25        # h per feeder unload (Estrada)
    handle_rate: float = 60.0     # parcels per worker-hour at the hub (choice)
    # --- capacities ---
    C_D: float = 200.0
    C_E: float = 48.0             # 0.24 x 200 (compact e-van) or 200
    C_b: float = 27.0             # 0.133 x 200
    C_T: float = 1200.0           # feeder box truck (Kin & Quak)
    uT: float = 1.0               # feeder utilisation
    # --- hubs ---
    f_s: float = 17000.0 / 365    # EUR/day per hub (Estrada: 50k/10y + 12k/y)
    rho_b: float = 3.5            # bike reach from a hub, km
    hub_extra: int = 0            # hubs beyond the minimum covering number
    psi: float = 0.0              # spatial-clustering dial (A1)
    dalpha_S: float = 0.0         # service-utility shift under hubs (A11)
    # --- conventions ---
    avoid: bool = False           # True: diesel tours bound for the annulus
                                  # must go around the zone (robustness)
    ro_fixed: bool = False        # A12-literal: annulus stem fixed at R=0 value
    pbar: float = 25.0
    # --- externality ---
    phi_d: float = 0.050          # EUR per diesel vehicle-km
    mintour: bool = False         # finite-route correction: at least one
                                  # vehicle tour per served segment and day
    # --- extra per-parcel cost of electric operation (switching friction) ---
    F_E: float = 0.0

    # ---------- derived ----------
    @property
    def dbar(self):
        return self.LAM / (PI * self.Rbar**2)

    def gam(self, tech, where="loc"):
        ct, cd = {"D": (self.ct_D, self.cd_D), "E": (self.ct_E, self.cd_E),
                  "B": (self.ct_B, self.cd_B)}[tech]
        v = self.v_loc if where == "loc" else self.v_lh
        return cd + self.wage_scale * ct / v

    def stem_cost(self, tech, legs):
        """Generalised cost of one direction of a depot stem with
        (total length, in-city length) = legs."""
        L, Lc = legs
        if self.stem_mode == "lh":
            return self.gam(tech, "lh") * L
        if self.stem_mode == "loc":
            return self.gam(tech, "loc") * L
        return self.gam(tech, "lh") * (L - Lc) + self.gam(tech, "loc") * Lc


    def h(self, tech):
        if tech == "D":
            return self.wage_scale * self.ct_D * self.stop_h
        if tech == "E":
            return self.wage_scale * self.ct_E * self.stop_h + self.F_E
        # hub: bike stop time + feeder unload + hub handling
        return self.wage_scale * (self.ct_B * self.stop_h
                                  + self.ct_D * self.unload_h / self.C_D
                                  + self.ct_B / self.handle_rate)

    def b(self, tech):
        if tech == "D":
            return self.gam("D") * self.kap * self.k
        if tech == "E":
            return self.gam("E") * self.kap * self.k
        return self.gam("B") * self.kapB * self.k      # hub: bike routing

    def lam(self, R):
        return (R / self.Rbar) ** 2

    def with_(self, **kw):
        return replace(self, **kw)


# ------------------------------------------------------------------
# geometry wrappers (carrier j = 0, 1); legs = (total, in-city) km
# ------------------------------------------------------------------
def legs_in(P, R, j):
    return G.stem_legs(P.rho[j], 0.0, round(R, 9), P.Rbar)

def legs_out(P, R, j, tech="D"):
    if P.ro_fixed:
        return G.stem_legs(P.rho[j], 0.0, P.Rbar, P.Rbar)
    Rr = round(min(R, P.Rbar - 1e-6), 9)
    if tech == "D" and P.avoid:
        return G.stem_legs(P.rho[j], Rr, P.Rbar, P.Rbar, Rr)
    return G.stem_legs(P.rho[j], Rr, P.Rbar, P.Rbar)

def r_in(P, R, j):
    return legs_in(P, R, j)[0]

def r_out(P, R, j, tech="D"):
    return legs_out(P, R, j, tech)[0]

def d_in(P, R, j):
    return G.mean_inzone_leg(P.rho[j], round(R, 9))

def n_hubs(P, R):
    n = G.n_hubs_min(R, P.rho_b)
    return None if n is None else n + P.hub_extra

def d_B(P, R):
    return G.mean_bike_stem(round(R, 9), n_hubs(P, R))

def legs_T(P, R, j):
    return G.feeder_legs(P.rho[j], round(R, 9), n_hubs(P, R), P.Rbar)


# ------------------------------------------------------------------
# cost coefficients
# ------------------------------------------------------------------
def a_in(P, R, j, arch, tau=0.0):
    """Density-independent in-zone unit cost a_i^theta(R)."""
    if arch == "D":
        return (P.h("D") + 2 * P.stem_cost("D", legs_in(P, R, j)) / P.C_D
                + tau * 2 * d_in(P, R, j) / P.C_D)
    if arch == "E":
        return P.h("E") + 2 * P.stem_cost("E", legs_in(P, R, j)) / P.C_E
    if arch == "S":
        return (P.h("S") + 2 * P.stem_cost("D", legs_T(P, R, j)) / (P.uT * P.C_T)
                + 2 * P.gam("B") * d_B(P, R) / P.C_b)
    raise ValueError(arch)

def b_in(P, arch, tau=0.0):
    if arch == "D":
        return P.b("D") + tau * P.kap * P.k
    return P.b(arch)

def a_out(P, R, j, tech):
    if tech == "D":
        return P.h("D") + 2 * P.stem_cost("D", legs_out(P, R, j, "D")) / P.C_D
    return P.h("E") + 2 * P.stem_cost("E", legs_out(P, R, j, "E")) / P.C_E

def K_hub(P, R, j, s_ref):
    """Coverage cost per potential citywide parcel."""
    return P.f_s * n_hubs(P, R) / P.LAM * (s_ref[j] ** P.psi)


# ------------------------------------------------------------------
# demand
# ------------------------------------------------------------------
def shares(P, alpha, p, active):
    """Logit (mu=1) or nested-logit shares over the active carriers.
    Returns (s, inclusive) where inclusive = ln(1 + sum of attractions)
    is the consumer-surplus log-sum."""
    v = alpha - P.beta * p
    s = np.zeros(2)
    if not any(active):
        return s, 0.0
    if P.mu == 1.0:
        x = np.where(active, np.exp(v), 0.0)
        H = 1.0 + x.sum()
        return x / H, np.log(H)
    y = np.where(active, np.exp(v / P.mu), 0.0)
    Y = y.sum()
    I = P.mu * np.log(Y)
    sg = np.exp(I) / (1.0 + np.exp(I))
    return sg * y / Y, np.log(1.0 + np.exp(I))


def calibrate_alpha(P, R=0.0, out=("D", "D")):
    """Attraction constants reproducing the target shares in the
    no-zone all-diesel equilibrium (first-order conditions)."""
    s = np.array(P.s_target)
    A = np.array([a_out(P, 0.0, j, out[j]) for j in range(2)])
    B = np.array([P.b(out[j]) for j in range(2)]) / np.sqrt(P.dbar)
    B = B * s ** (P.psi / 2)          # footprint weight at reference shares
    MC = A + B / (2 * np.sqrt(s))
    if P.mu == 1.0:
        p = MC + 1.0 / (P.beta * (1 - s))
        return np.log(s / (1 - s.sum())) + P.beta * p
    sg = s.sum(); sc = s / sg
    p = MC + 1.0 / (P.beta * ((1 - sc) / P.mu + sc * (1 - sg)))
    I = np.log(sg / (1 - sg))
    v = P.mu * np.log(sc) + I
    return v + P.beta * p


# ------------------------------------------------------------------
# stage 3
# ------------------------------------------------------------------
@dataclass
class Sub:
    """A stage-3 subgame: coefficients of each carrier on each side."""
    lam: float
    alpha_in: np.ndarray
    alpha_out: np.ndarray
    a_i: np.ndarray       # in-zone intercepts (nan if exit)
    B_i: np.ndarray       # in-zone density coefficients (per sqrt share)
    a_o: np.ndarray
    B_o: np.ndarray
    K: np.ndarray
    act: tuple            # in-zone active flags
    tech_in: tuple
    tech_out: tuple
    tau: float = 0.0
    # finite-route data: cost of one return stem, capacity, vehicles needed
    st_i: np.ndarray = None
    cap_i: np.ndarray = None
    un_i: np.ndarray = None
    st_o: np.ndarray = None
    cap_o: np.ndarray = None


def profit(P, sub, p, j):
    si, _ = shares(P, sub.alpha_in, p, sub.act)
    so, _ = shares(P, sub.alpha_out, p, (True, True))
    out = (1 - sub.lam) * (so[j] * (p[j] - sub.a_o[j]) - sub.B_o[j] * np.sqrt(so[j]))
    if sub.act[j] and sub.lam > 0:
        out += sub.lam * (si[j] * (p[j] - sub.a_i[j]) - sub.B_i[j] * np.sqrt(si[j]))
    if P.mintour:
        out -= sub.st_o[j] * max(0.0, 1.0 / P.LAM - (1 - sub.lam) * so[j] / sub.cap_o[j])
        if sub.act[j] and sub.lam > 0:
            out -= sub.st_i[j] * max(0.0, sub.un_i[j] / P.LAM - sub.lam * si[j] / sub.cap_i[j])
    return out - sub.K[j]


def _profit_grid(P, sub, p_other, j, grid):
    """Vectorised profit of carrier j over a price grid."""
    pj = grid
    po = np.full_like(grid, p_other)
    pm = (np.stack([pj, po]) if j == 0 else np.stack([po, pj]))
    def sh(alpha, act):
        v = alpha[:, None] - P.beta * pm
        if P.mu == 1.0:
            x = np.exp(v) * np.array(act, float)[:, None]
            return x / (1.0 + x.sum(0))
        y = np.exp(v / P.mu) * np.array(act, float)[:, None]
        Y = y.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            I = P.mu * np.log(Y)
            sg = 1.0 / (1.0 + np.exp(-I))
            s = np.where(Y > 0, sg * y / np.where(Y > 0, Y, 1.0), 0.0)
        return s
    so = sh(sub.alpha_out, (True, True))[j]
    out = (1 - sub.lam) * (so * (pj - sub.a_o[j]) - sub.B_o[j] * np.sqrt(so))
    if sub.act[j] and sub.lam > 0:
        si = sh(sub.alpha_in, sub.act)[j]
        out = out + sub.lam * (si * (pj - sub.a_i[j]) - sub.B_i[j] * np.sqrt(si))
    if P.mintour:
        out = out - sub.st_o[j] * np.maximum(0.0, 1.0 / P.LAM - (1 - sub.lam) * so / sub.cap_o[j])
        if sub.act[j] and sub.lam > 0:
            out = out - sub.st_i[j] * np.maximum(0.0, sub.un_i[j] / P.LAM - sub.lam * si / sub.cap_i[j])
    return out - sub.K[j]


def best_response(P, sub, p_other, j, n=1500):
    """Global best response on [0, pbar]: dense grid, then two rounds of
    local grid refinement around the best grid point (no concavity is
    assumed)."""
    lo, hi = 0.0, P.pbar
    for it in range(4):
        grid = np.linspace(lo, hi, n)
        val = _profit_grid(P, sub, p_other, j, grid)
        i = int(np.argmax(val))
        step = grid[1] - grid[0]
        lo, hi = max(0.0, grid[i] - step), min(P.pbar, grid[i] + step)
    return 0.5 * (lo + hi), float(val[i])


def solve_stage3(P, sub, p0=None, tol=2e-7, maxit=200):
    """Best-response iteration with global best responses.  Returns
    (p, converged)."""
    p = np.array([sub.a_o[0] + 2.5, sub.a_o[1] + 2.5]) if p0 is None else np.array(p0, float)
    for it in range(maxit):
        pn = p.copy()
        pn[0], _ = best_response(P, sub, p[1], 0)
        pn[1], _ = best_response(P, sub, pn[0], 1)
        if np.max(np.abs(pn - p)) < tol:
            return pn, True
        p = pn
    return p, False


def foc_fixed_point(P, sub, tol=1e-13, maxit=8000):
    """Fast path for no-exit multinomial-logit subgames (common shares):
    damped iteration on the markup equation p = MC(s) + 1/(beta (1-s))."""
    lam = sub.lam
    A = lam * np.nan_to_num(sub.a_i) + (1 - lam) * sub.a_o
    B = lam * np.nan_to_num(sub.B_i) + (1 - lam) * sub.B_o
    al = sub.alpha_out
    p = A + 2.5
    for _ in range(maxit):
        x = np.exp(al - P.beta * p); s = x / (1 + x.sum())
        pn = A + B / (2 * np.sqrt(s)) + 1 / (P.beta * (1 - s))
        if np.max(np.abs(pn - p)) < tol:
            p = pn; break
        p = 0.5 * p + 0.5 * pn
    return p


def equilibrium(P, sub, check=True):
    """Stage-3 equilibrium of a subgame.  Uses the first-order fixed
    point when both carriers serve everywhere under multinomial logit
    with identical in- and out-of-zone attractions, and verifies it
    against global best responses; otherwise iterates global best
    responses.  Returns dict."""
    fast = (all(sub.act) and P.mu == 1.0 and not P.mintour
            and np.allclose(sub.alpha_in, sub.alpha_out))
    ok = True
    if fast:
        p = foc_fixed_point(P, sub)
        if check:
            for j in range(2):
                br, val = best_response(P, sub, p[1 - j], j)
                if val > profit(P, sub, p, j) + 1e-8:
                    fast = False
                    break
    if not fast:
        p, ok = solve_stage3(P, sub)
    si, Ii = shares(P, sub.alpha_in, p, sub.act)
    so, Io = shares(P, sub.alpha_out, p, (True, True))
    prof = np.array([profit(P, sub, p, j) for j in range(2)])
    return dict(p=p, s_in=si, s_out=so, I_in=Ii, I_out=Io, profit=prof, ok=ok)


# ------------------------------------------------------------------
# profiles -> subgames
# ------------------------------------------------------------------
def make_sub(P, alpha, R, prof_in, prof_out, tau=0.0, s_ref=None):
    """prof_in[j] in {D,E,S,X}; prof_out[j] in {D,E}."""
    s_ref = np.array(P.s_target) if s_ref is None else s_ref
    lam = P.lam(R)
    w = s_ref ** (P.psi / 2)
    sq = np.sqrt(P.dbar)
    a_i = np.full(2, np.nan); B_i = np.full(2, np.nan); K = np.zeros(2)
    a_o = np.zeros(2); B_o = np.zeros(2)
    st_i = np.zeros(2); cap_i = np.ones(2); un_i = np.zeros(2)
    st_o = np.zeros(2); cap_o = np.ones(2)
    alpha_in = np.array(alpha, float).copy()
    for j in range(2):
        to = prof_out[j]
        st_o[j] = 2 * P.stem_cost(to, legs_out(P, R, j, to))
        cap_o[j] = P.C_D if to == "D" else P.C_E
        th0 = prof_in[j]
        if th0 in ("D", "E") and lam > 0:
            st_i[j] = 2 * P.stem_cost(th0, legs_in(P, R, j)); un_i[j] = 1.0
            cap_i[j] = P.C_D if th0 == "D" else P.C_E
        elif th0 == "S" and lam > 0:
            st_i[j] = 2 * P.stem_cost("D", legs_T(P, R, j)); un_i[j] = float(n_hubs(P, R))
            cap_i[j] = P.uT * P.C_T
        a_o[j] = a_out(P, R, j, prof_out[j])
        B_o[j] = P.b(prof_out[j]) * w[j] / sq
        th = prof_in[j]
        if th != "X" and lam > 0:
            a_i[j] = a_in(P, R, j, th, tau)
            B_i[j] = b_in(P, th, tau) * w[j] / sq
            if th == "S":
                K[j] = K_hub(P, R, j, s_ref)
                alpha_in[j] += P.dalpha_S
    act = tuple(th != "X" for th in prof_in)
    return Sub(lam, alpha_in, np.array(alpha, float), a_i, B_i, a_o, B_o, K,
               act, tuple(prof_in), tuple(prof_out), tau,
               st_i, cap_i, un_i, st_o, cap_o)


def outcome(P, alpha, R, prof_in, prof_out, tau=0.0):
    """Equilibrium, welfare and emissions of one architecture profile."""
    sub = make_sub(P, alpha, R, prof_in, prof_out, tau)
    eq = equilibrium(P, sub)
    lam = sub.lam; sq = np.sqrt(P.dbar)
    w = np.array(P.s_target) ** (P.psi / 2)
    km_in = 0.0; km_out = 0.0; taxed = 0.0
    for j in range(2):
        si, so = eq["s_in"][j], eq["s_out"][j]
        if prof_out[j] == "D":
            km_out += (1 - lam) * (so * 2 * r_out(P, R, j, "D") / P.C_D
                                   + P.kap * P.k * w[j] * np.sqrt(so) / sq)
        if prof_in[j] == "D" and lam > 0:
            din = d_in(P, R, j)
            local = P.kap * P.k * w[j] * np.sqrt(si) / sq
            km_in += lam * (si * 2 * din / P.C_D + local)
            km_out += lam * si * 2 * (r_in(P, R, j) - din) / P.C_D
            taxed += lam * (si * 2 * din / P.C_D + local)
    cs = (lam * eq["I_in"] + (1 - lam) * eq["I_out"]) / P.beta
    rev = tau * taxed
    W = cs + eq["profit"].sum() + rev - P.phi_d * (km_in + km_out)
    eq.update(cs=cs, rev=rev, km_in=km_in, km_out=km_out, W=W,
              prof_in=tuple(prof_in), prof_out=tuple(prof_out), R=R, tau=tau)
    return eq


# ------------------------------------------------------------------
# stage 2
# ------------------------------------------------------------------
def actions(P, R, regime, out_choice=False):
    """Admissible stage-2 actions (in-zone architecture, out-zone tech)."""
    if R <= 1e-9:
        ins = ["D"] if not out_choice else ["-"]
    else:
        ins = []
        if regime in ("laissez", "fee"):
            ins.append("D")
        ins.append("E")
        if n_hubs(P, R) is not None:
            ins.append("S")
        if R < P.Rbar - 1e-9:
            ins.append("X")
    outs = ["D", "E"] if out_choice else ["D"]
    return [(i, o) for i in ins for o in outs]


class Stage2:
    """Architecture game at radius R.  Payoffs are continuation profits;
    pure equilibria are found by unilateral-deviation tests."""

    def __init__(self, P, alpha, R, regime="mandate", tau=0.0, out_choice=False):
        self.P, self.alpha, self.R, self.regime, self.tau = P, alpha, R, regime, tau
        self.acts = actions(P, R, regime, out_choice)
        self.out = {}
        for a1 in self.acts:
            for a2 in self.acts:
                pin = (self._in(a1), self._in(a2)); pout = (a1[1], a2[1])
                self.out[(a1, a2)] = outcome(P, alpha, R, pin, pout, tau)

    def _in(self, a):
        if a[0] == "-":          # no zone: in-zone tech = out-zone tech
            return a[1]
        return a[0]

    def pure_equilibria(self, tol=1e-9):
        eqs = []
        for (a1, a2), o in self.out.items():
            ok = True
            for d in self.acts:
                if d != a1 and self.out[(d, a2)]["profit"][0] > o["profit"][0] + tol:
                    ok = False; break
            if ok:
                for d in self.acts:
                    if d != a2 and self.out[(a1, d)]["profit"][1] > o["profit"][1] + tol:
                        ok = False; break
            if ok:
                eqs.append((a1, a2))
        return eqs

    def margin(self, prof):
        """Smallest loss from a unilateral deviation at a profile."""
        a1, a2 = prof; o = self.out[prof]
        m = np.inf
        for d in self.acts:
            if d != a1:
                m = min(m, o["profit"][0] - self.out[(d, a2)]["profit"][0])
            if d != a2:
                m = min(m, o["profit"][1] - self.out[(a1, d)]["profit"][1])
        return m


def label(prof):
    """Compact label of an action profile, e.g. 'S-E'."""
    return "-".join(a[0] if a[0] != "-" else a[1] for a in prof)
