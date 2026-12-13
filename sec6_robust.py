"""Section 6.5 and supplement: robustness of the Dutch results.

Each variant recalibrates the attraction constants to the same baseline
shares, re-solves the no-policy technology game and the mandate game
with the full action set on 50 radii, refines every switching radius by
bisection, and reports which conclusions are preserved.

Run:  python3 sec6_robust.py     (about three minutes on 2 cores)
Writes out/robust.json.
"""
import json, os, sys, time
import numpy as np
from zez_run import *

os.makedirs("out", exist_ok=True)
Rg = np.linspace(0.1, 4.9, 49)

def summarize(tag, P, verbose=True):
    t0 = time.time()
    alpha = calibrate_alpha(P)
    g0 = Stage2(P, alpha, 0.0, "laissez", out_choice=True)
    e0 = g0.pure_equilibria()
    nopol = "/".join(sorted(label(e) for e in e0)) or "none"
    b0 = g0.out[e0[0]]
    oc = nopol != "D-D"
    sw = sweep(P, alpha, Rg, "mandate", out_choice=oc)
    nmulti = sum(1 for r in sw if r["n"] != 1)
    labs = [r["eqs"][0]["lab"] if r["n"] else "none" for r in sw]
    pts = []
    for i in range(len(sw) - 1):
        if labs[i] != labs[i + 1]:
            for Rs, la, lb in refine_switches(P, alpha, sw[i]["R"], sw[i + 1]["R"], out_choice=oc):
                pts.append((round(Rs, 3), la.split(":")[0], lb.split(":")[0]))
    hubs_any = any("S" in l for l in labs)
    seq = [p[2] for p in pts]
    if not hubs_any:
        order = "-"
    else:
        f = next((x for x in seq if "S" in x), None)
        order = {"S-E": "larger", "E-S": "smaller", "S-S": "together"}.get(f, "?")
    first = [next((p[0] for p in pts if p[2].split("-")[j] == "S"), None) for j in range(2)]
    hub_end = max((r["R"] for r, l in zip(sw, labs) if "S" in l), default=None)
    def conc(R, pin):
        try:
            return conc_fd(P, alpha, R, pin, ("D", "D"))
        except Exception:
            return np.nan
    c_van = conc(3.0, ("E", "E")) if nopol == "D-D" else np.nan
    r22 = min(sw, key=lambda r: abs(r["R"] - 2.2)); l22 = r22["eqs"][0]["lab"] if r22["n"] else "none"
    c_eq = conc(2.2, tuple(l22.split("-"))) if (nopol == "D-D" and "X" not in l22 and l22 != "none") else np.nan
    Wm = np.array([r["eqs"][0]["W"] if r["n"] else np.nan for r in sw]) - b0["W"]
    k = int(np.nanargmax(Wm)); Rstar = sw[k]["R"] if Wm[k] > 1e-7 else 0.0
    r3 = min(sw, key=lambda r: abs(r["R"] - 3.0))
    dW3 = r3["eqs"][0]["W"] - b0["W"] if r3["n"] else np.nan
    # break-even damage (path does not depend on phi_d)
    km0 = b0["km_in"] + b0["km_out"]; S0 = b0["W"] + P.phi_d * km0
    be = np.inf
    for r in sw:
        if r["n"]:
            e = r["eqs"][0]; S = e["W"] + P.phi_d * e["km"]
            if km0 - e["km"] > 1e-9:
                be = min(be, (S0 - S) / (km0 - e["km"]))
    # laissez-faire game with a designated zone: is diesel still chosen?
    lf = sweep(P, alpha, np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.4, 4.0, 4.8]), "laissez", out_choice=oc)
    lf_labs = sorted({r["eqs"][0]["lab"] if r["n"] else "none" for r in lf})
    lf3 = [r for r in lf if abs(r["R"] - 3.0) < 1e-9][0]
    dW3_lf = (r3["eqs"][0]["W"] - lf3["eqs"][0]["W"]) if (r3["n"] and lf3["n"]) else np.nan
    # conditions of Theorem 2 along the equilibrium path (multinomial logit only)
    hyp = None
    if P.mu == 1.0 and nopol == "D-D":
        hyp = True
        for rr, lab in zip(sw, labs):
            if "X" in lab or lab == "none":
                continue
            hyp &= branch_conditions(P, alpha, rr["R"], tuple(lab.split("-")), ("D", "D"))
    res = dict(tag=tag, nopolicy=nopol, laissez=lf_labs, dW3_lf=dW3_lf, hyp=hyp, gain=float(max(Wm[k], 0.0)), switches=pts, first=first, hub_end=hub_end, order=order,
               c_van=c_van, c_eq=c_eq, arch22=l22, dW3=dW3, Rstar=Rstar, breakeven=be,
               multi=nmulti, exit=any("X" in l for l in labs))
    if verbose:
        print(f"[{tag}] ({time.time()-t0:.0f}s) no-policy {nopol}; switches {pts}; order {order};"
              f" conc van {c_van:+.4f}, eq({l22}) {c_eq:+.4f}; dW(R=3) {dW3:+.4f}; R* {Rstar:.2f};"
              f" break-even {be:.3f}; radii with !=1 eq {nmulti}; exit eq {res['exit']};"
              f" laissez-faire zone game: {lf_labs}; Thm 2 conditions {hyp}; best gain {max(Wm[k],0):.5f}")
        sys.stdout.flush()
    return res

if __name__ == "__main__":
    P = Params()
    V = [("baseline", P),
         # demand
         ("beta = 0.52 (minus one s.d.)", P.with_(beta=0.52)),
         ("beta = 1.16 (plus one s.d.)", P.with_(beta=1.16)),
         ("beta = 1.226 (base coefficient)", P.with_(beta=1.226)),
         ("pickup share 0.10", P.with_(s_target=(0.55 * 0.90 / 0.95, 0.40 * 0.90 / 0.95))),
         ("pickup share 0.30", P.with_(s_target=(0.55 * 0.70 / 0.95, 0.40 * 0.70 / 0.95))),
         ("nested logit, mu = 0.75", P.with_(mu=0.75)),
         ("nested logit, mu = 0.50", P.with_(mu=0.50)),
         # geometry and access
         ("stems at line-haul speed", P.with_(stem_mode="lh")),
         ("stems at urban speed", P.with_(stem_mode="loc")),
         ("diesel through traffic excluded", P.with_(avoid=True)),
         ("annulus stem fixed (A12 literal)", P.with_(ro_fixed=True)),
         ("depots at 6 and 8 km", P.with_(rho=(6.0, 8.0))),
         ("depots at 9 and 9 km", P.with_(rho=(9.0, 9.0))),
         # hubs and coverage
         ("hub cost x 2", P.with_(f_s=2 * P.f_s)),
         ("hub cost x 8 (submitted value)", P.with_(f_s=8 * P.f_s)),
         ("one hub above the covering minimum", P.with_(hub_extra=1)),
         ("three hubs above the covering minimum", P.with_(hub_extra=3)),
         ("bike reach 2.5 km", P.with_(rho_b=2.5)),
         ("hub handling 40 parcels/h", P.with_(handle_rate=40.0)),
         ("hub handling 90 parcels/h", P.with_(handle_rate=90.0)),
         ("feeder half full", P.with_(uT=0.5)),
         ("clustering psi = 0.5", P.with_(psi=0.5)),
         ("clustering psi = 1.0", P.with_(psi=1.0)),
         ("hub service penalty -0.05", P.with_(dalpha_S=-0.05)),
         ("hub service penalty -0.10", P.with_(dalpha_S=-0.10)),
         ("hub service penalty -0.25", P.with_(dalpha_S=-0.25)),
         # costs
         ("time costs x 1.3 (Dutch wages)", P.with_(wage_scale=1.3)),
         ("stop time 3 min", P.with_(stop_h=3 / 60, C_D=138.0, C_E=48.0)),
         ("e-van capacity 64", P.with_(C_E=64.0)),
         ("e-van capacity 80", P.with_(C_E=80.0)),
         ("full-size e-van (200)", P.with_(C_E=200.0)),
         ]
    only = sys.argv[1:]
    out = []
    for tag, Pv in V:
        if only and not any(o in tag for o in only):
            continue
        out.append(summarize(tag, Pv))
    json.dump(out, open("out/robust.json" if not only else "out/robust_partial.json", "w"), indent=1, default=float)
