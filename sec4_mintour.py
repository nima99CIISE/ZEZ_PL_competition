"""Finite-route (minimum one tour) correction (response to R3.5).

  A. Dutch mandate path with at least one vehicle tour per served
     segment and day: switching radii, exit at very small zones,
     parcels per route and tour times.
  B. Thin-market experiment: Dutch primitives with market density scaled
     down by theta.  Binary participation game (serve the city or stay
     out, payoff zero) under the continuous approximation and under the
     finite-route correction: at which density does the both-serve
     equilibrium disappear, and what do routes look like there?
  C. Physical reading of the stylised tipping examples of Section 4.

Run:  python3 sec4_mintour.py
"""
import json, os
import numpy as np
from zez_run import *

os.makedirs("out", exist_ok=True)
OUT = {}
P = Params(); alpha = calibrate_alpha(P)

print("=" * 74); print("A. Dutch path with the finite-route correction"); print("=" * 74)
Pm = P.with_(mintour=True); am = calibrate_alpha(Pm)
Rg = np.linspace(0.05, 4.95, 99)
sw = sweep(Pm, am, Rg, "mandate", out_choice=False)
labs = [r["eqs"][0]["lab"] if r["n"] else "none" for r in sw]
print("equilibria per radius:", sorted({r["n"] for r in sw}))
pts = []
for i in range(len(sw) - 1):
    if labs[i] != labs[i + 1]:
        for Rs, la, lb in refine_switches(Pm, am, sw[i]["R"], sw[i + 1]["R"], out_choice=False):
            pts.append((round(Rs, 4), la.split(":")[0], lb.split(":")[0]))
            lam = Pm.lam(Rs); q = lam * Pm.LAM * np.array(Pm.s_target)
            print(f"  switch at R={Rs:.4f}: {la.split(':')[0]} -> {lb.split(':')[0]};"
                  f" in-zone parcels/day at baseline shares: {q[0]:.0f}, {q[1]:.0f}")
OUT["A"] = pts
print("\nroutes at selected radii (baseline shares):")
rt = []
for R in (0.119, 0.5, 1.0, 2.0, 3.0):
    lam = P.lam(R); q = lam * P.LAM * np.array(P.s_target); n = n_hubs(P, R)
    row = dict(R=R, q=q.tolist(), compact_tours=(q / 48).tolist(), diesel_tours=(q / 200).tolist(),
               hubs=n, feeder_fill=(q / n / 1200).tolist(), bike_tours=(q / 27).tolist())
    rt.append(row)
    print(f"  R={R}: parcels/day {q.round(0)}; compact-van tours {np.round(q/48,1)}; hubs {n};"
          f" feeder load per hub {np.round(q/n,0)} of 1200; bike tours {np.round(q/27,0)}")
OUT["routes"] = rt

print("=" * 74); print("B. thin-market experiment (no zone, diesel)"); print("=" * 74)
def cont(Pq, al, who):
    """Continuation profits when the carriers in `who` serve."""
    a = np.array(al, float).copy()
    for j in range(2):
        if j not in who: a[j] = -60.0
    sub = make_sub(Pq, a, 0.0, ("D", "D"), ("D", "D"))
    p, ok = solve_stage3(Pq, sub)
    pr = np.array([profit(Pq, sub, p, j) for j in range(2)])
    s, _ = shares(Pq, a, p, (True, True))
    for j in range(2):
        if j not in who: pr[j] = 0.0
    return p, s, pr, ok
res = {}
for mode in (False, True):
    Pq0 = P.with_(mintour=mode)
    rows = []
    for th in np.logspace(0, -4.5, 46):
        Pq = Pq0.with_(LAM=P.LAM * th)
        p, s, pr, ok = cont(Pq, alpha, (0, 1))
        _, s1, pr1, _ = cont(Pq, alpha, (0,))
        _, s2, pr2, _ = cont(Pq, alpha, (1,))
        rows.append(dict(theta=float(th), ok=bool(ok), s=s.tolist(), pr=pr.tolist(),
                         mono1=float(pr1[0]), mono2=float(pr2[1]), p=p.tolist()))
    res[mode] = rows
    # largest theta at which the both-serve profile fails for some carrier
    fail = [r for r in rows if min(r["pr"]) < 0]
    tag = "finite-route" if mode else "continuous approximation"
    if fail:
        r = fail[0]; q = P.LAM * r["theta"] * np.array(r["s"])
        km_stop = P.kap * P.k / np.sqrt(P.dbar * r["theta"] * np.array(r["s"]))
        load = np.minimum(q, P.C_D)
        tour_h = load * P.stop_h + load * km_stop / P.v_loc + 2 * (3.34 / P.v_lh + 5.05 / P.v_loc)
        print(f"{tag}: both-serve profits turn negative at theta={r['theta']:.2e}"
              f" (market {P.LAM*r['theta']:.0f} parcels/day, density {P.dbar*r['theta']:.2f}/km2);"
              f" carrier volumes {q.round(1)} parcels/day; parcels per route {load.round(1)};"
              f" tour time {tour_h.round(1)} h; km between stops {km_stop.round(1)};"
              f" profits {np.round(r['pr'],3)}; monopoly profits {r['mono1']:.3f}, {r['mono2']:.3f}")
    else:
        print(f"{tag}: both-serve profits stay positive on the whole grid")
OUT["B"] = {("mintour" if k else "ca"): v for k, v in res.items()}

print("=" * 74); print("C. physical reading of the stylised examples"); print("=" * 74)
bD = P.b("D")
for name, B, beta in (("Numerical example 1 (B=2.5)", 2.5, 1.2), ("Proposition 1 instance, in-zone (B=2.5)", 2.5, 1.2),
                      ("Numerical example 2, mandate (B=2.512)", 2.512, 1.2), ("verification cases (B=0.22)", 0.22, 1.226)):
    d = (bD / B) ** 2
    print(f"  {name}: with the calibrated diesel routing coefficient b_D={bD:.3f}, B corresponds to"
          f" a market density of {d:.3f} parcels/km2/day ({d*np.pi*25:.0f} parcels/day in the 5-km disc);"
          f" Dutch density is {P.dbar:.0f}, a factor {P.dbar/d:,.0f} higher")
json.dump(OUT, open("out/mintour.json", "w"), indent=1, default=float)
