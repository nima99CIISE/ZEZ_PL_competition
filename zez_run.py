"""Radius sweeps of the stage-2 game and summary statistics."""
import numpy as np
from multiprocessing import Pool
from zez_model import *

def _one(args):
    P, alpha, R, regime, tau, out_choice = args
    g = Stage2(P, alpha, R, regime, tau, out_choice)
    eqs = g.pure_equilibria()
    res = []
    for e in eqs:
        o = g.out[e]
        res.append(dict(prof=e, lab=label(e), W=o["W"], profit=o["profit"],
                        s_in=o["s_in"], s_out=o["s_out"], p=o["p"],
                        km=o["km_in"] + o["km_out"], km_in=o["km_in"],
                        cs=o["cs"], rev=o["rev"], margin=g.margin(e), ok=o["ok"]))
    allok = all(o["ok"] for o in g.out.values())
    return dict(R=R, eqs=res, n=len(eqs), allok=allok)

def sweep(P, alpha, Rgrid, regime="mandate", tau=0.0, out_choice=False, procs=8):
    args = [(P, alpha, float(R), regime, tau, out_choice) for R in Rgrid]
    with Pool(procs) as pool:
        return pool.map(_one, args)

def path_segments(sw):
    segs = []; cur = None
    for r in sw:
        lab = "/".join(sorted(e["lab"] for e in r["eqs"])) if r["n"] else "none"
        if lab != cur:
            segs.append((round(r["R"], 3), lab)); cur = lab
    return segs

def first(sw):
    """Outcome at each radius under the first equilibrium (unique in practice)."""
    return [r["eqs"][0] if r["n"] else None for r in sw]


# ------------------------------------------------------------------
# helpers used by the Section 6 scripts
# ------------------------------------------------------------------
def ne_labels(P, alpha, R, regime="mandate", tau=0.0, out_choice=True):
    g = Stage2(P, alpha, R, regime, tau, out_choice)
    eqs = g.pure_equilibria()
    return "/".join(sorted(label(e) + ":" + "".join(a[1] for a in e) for e in eqs)) or "none", g, eqs

def bisect_switch(P, alpha, Ra, Rb, regime="mandate", tau=0.0, out_choice=True, tol=1e-4):
    """Refine the radius at which the equilibrium label changes between
    two grid points Ra < Rb (labels differ at the ends)."""
    la = ne_labels(P, alpha, Ra, regime, tau, out_choice)[0]
    lb = ne_labels(P, alpha, Rb, regime, tau, out_choice)[0]
    assert la != lb
    while Rb - Ra > tol:
        Rm = 0.5 * (Ra + Rb)
        lm = ne_labels(P, alpha, Rm, regime, tau, out_choice)[0]
        if lm == la:
            Ra = Rm
        else:
            Rb = Rm
            lb = lm if lm != la else lb
    return 0.5 * (Ra + Rb), la, lb

def reduced(P, alpha, R, prof_in, prof_out, tau=0.0):
    """Reduced-form coefficients A_i, B_i of a no-exit profile."""
    sub = make_sub(P, alpha, R, prof_in, prof_out, tau)
    A = sub.lam * sub.a_i + (1 - sub.lam) * sub.a_o if sub.lam > 0 else sub.a_o
    B = sub.lam * sub.B_i + (1 - sub.lam) * sub.B_o if sub.lam > 0 else sub.B_o
    return A, B

def theory_quantities(P, alpha, R, prof_in, prof_out, h=1e-5):
    """sigma_i, N_i, Phi', u_i, and the Prop. 3 decomposition at a
    no-exit multinomial-logit profile."""
    A, B = reduced(P, alpha, R, prof_in, prof_out)
    o = outcome(P, alpha, R, prof_in, prof_out)
    s = o["s_out"]; p = o["p"]; beta = P.beta
    H = 1.0 + np.exp(alpha - beta * p).sum()
    sig = (beta * B / 4) ** 2
    N = s / (beta * (1 - s) ** 2) - B / (4 * np.sqrt(s))
    d = 1 / beta + N
    Phi = np.sum(s * N / d)
    A2, B2 = reduced(P, alpha, R + h, prof_in, prof_out)
    A1, B1 = reduced(P, alpha, R - h, prof_in, prof_out)
    u = (A2 - A1) / (2 * h) + (B2 - B1) / (2 * h) / (2 * np.sqrt(s))
    w = H * s / d
    dH = -np.sum(w * u) / (1 - Phi)
    burden = u[1] / d[1] - u[0] / d[0]
    agg = (N[0] / d[0] - N[1] / d[1]) * dH / H
    return dict(s=s, p=p, H=H, sigma=sig, N=N, d=d, Phi=Phi, u=u, dHdR=dH,
                burden=burden, agg=agg, conc=burden + agg)

def conc_fd(P, alpha, R, prof_in, prof_out, h=1e-3):
    """Finite-difference d ln(s1/s2)/dR of in-zone-equal shares."""
    a = outcome(P, alpha, R - h, prof_in, prof_out)["s_out"]
    b = outcome(P, alpha, R + h, prof_in, prof_out)["s_out"]
    return (np.log(b[0] / b[1]) - np.log(a[0] / a[1])) / (2 * h)

def multistart(P, sub, n=40, seed=7):
    """Distinct stage-3 equilibria found from random starting prices."""
    rng = np.random.default_rng(seed)
    found = []
    for _ in range(n):
        p0 = rng.uniform(0.5, P.pbar - 0.5, 2)
        p, ok = solve_stage3(P, sub, p0)
        if ok and not any(np.max(np.abs(p - q)) < 1e-4 for q in found):
            found.append(p)
    return found


def refine_switches(P, alpha, Ra, Rb, regime="mandate", tau=0.0, out_choice=True, n=24, tol=1e-4):
    """All label changes between two coarse grid points: scan a local
    grid, then bisect each change."""
    xs = np.linspace(Ra, Rb, n + 1)
    labs = [ne_labels(P, alpha, float(x), regime, tau, out_choice)[0] for x in xs]
    out = []
    for i in range(n):
        if labs[i] != labs[i + 1]:
            Rs, la, lb = bisect_switch(P, alpha, float(xs[i]), float(xs[i + 1]), regime, tau, out_choice, tol)
            out.append((Rs, labs[i], labs[i + 1]))
    return out


def branch_conditions(P, alpha, R, prof_in, prof_out):
    """Conditions of Theorem 2 at a no-exit multinomial-logit profile:
    shares against the curvature bound, and the aggregative slope."""
    A, B = reduced(P, alpha, R, prof_in, prof_out)
    o = outcome(P, alpha, R, prof_in, prof_out)
    s = o["s_out"]; beta = P.beta
    sig = (beta * B / 4) ** 2
    N = s / (beta * (1 - s) ** 2) - B / (4 * np.sqrt(s))
    Phi = np.sum(s * N / (1 / beta + N))
    return bool(np.all(s >= sig)) and bool(Phi < s.sum() < 1)
