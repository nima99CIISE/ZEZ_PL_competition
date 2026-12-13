"""Section 6.4: welfare, emissions and instruments in the Dutch calibration.

  A. mandate against the technology-consistent no-policy benchmark
  B. break-even damage valuation and the optimal radius
  C. full-size electric vans: redundancy, and the switching-friction window
  D. compliance architecture by e-van capacity (regime map)
  E. fee versus mandate at a common radius; common-abatement comparison

Run:  python3 sec6_policy.py     (about six minutes on 2 cores)
Writes out/policy.json.
"""
import json, os, time
import numpy as np
from zez_run import *

os.makedirs("out", exist_ok=True)
OUT = {}
P = Params()
alpha = calibrate_alpha(P)
CO2 = 293.32e-6                      # tonnes CO2 per diesel vkm (local factor)
Rg = np.linspace(0.05, P.Rbar - 0.05, 100)

def hdr(t):
    print("=" * 74); print(t); print("=" * 74)

def parts(o):
    """Welfare components that do not depend on the damage valuation."""
    return dict(cs=o["cs"], pi=float(np.sum(o["profit"])), rev=o["rev"],
                km=o["km_in"] + o["km_out"], km_in=o["km_in"])

# ------------------------------------------------------------------ A
hdr("A. mandate versus the no-policy benchmark (compact e-van)")
o0 = outcome(P, alpha, 0.0, ("D", "D"), ("D", "D")); b0 = parts(o0)
sw = sweep(P, alpha, Rg, "mandate", out_choice=True)
path = []
for r in sw:
    e = r["eqs"][0]
    path.append(dict(R=r["R"], lab=e["lab"], cs=e["cs"], pi=float(np.sum(e["profit"])),
                     pi1=float(e["profit"][0]), pi2=float(e["profit"][1]),
                     km=e["km"], p1=float(e["p"][0]), p2=float(e["p"][1]),
                     s1=float(e["s_in"][0]), s2=float(e["s_in"][1])))
van = []                                      # van-compliance counterfactual branch
for R in Rg:
    o = outcome(P, alpha, float(R), ("E", "E"), ("D", "D"))
    van.append(dict(R=float(R), cs=o["cs"], pi=float(np.sum(o["profit"])), km=o["km_in"] + o["km_out"]))
def W(x, phi): return x["cs"] + x["pi"] - phi * x["km"]
W0 = {phi: b0["cs"] + b0["pi"] - phi * b0["km"] for phi in (0.0069, 0.05, 0.10)}
print(f"no policy: CS {b0['cs']:.4f}, profits {b0['pi']:.4f}, diesel vkm {b0['km']*P.LAM:.0f}/day"
      f" ({b0['km']*P.LAM*CO2:.2f} t CO2/day)")
for phi in (0.0069, 0.05, 0.10):
    dW = np.array([W(x, phi) - W0[phi] for x in path])
    i = int(np.argmax(dW))
    print(f"phi_d={phi}: max over radii of W(R)-W0 = {dW[i]:+.5f} at R={path[i]['R']:.2f};"
          f"  R* = {0.0 if dW[i] < 0 else path[i]['R']:.2f};  W(Rbar-)-W0 = {dW[-1]:+.4f}")
print("\n  R    arch     dCS     dProfit  d(vkm)/day  tCO2/day  dW(0.05)  van-branch dW  cost EUR/in-zone parcel  EUR/tCO2")
table = []
for Rq in (1.0, 2.0, 3.0, 4.0, 4.95):
    x = min(path, key=lambda z: abs(z["R"] - Rq)); v = min(van, key=lambda z: abs(z["R"] - Rq))
    lam = P.lam(x["R"])
    dcs = x["cs"] - b0["cs"]; dpi = x["pi"] - b0["pi"]; dkm = (x["km"] - b0["km"]) * P.LAM
    res = -(dcs + dpi)                         # resource cost per parcel potential
    inzone = lam * (x["s1"] + x["s2"])         # in-zone home-delivered parcels per potential
    cost_parcel = res / inzone
    eur_t = res * P.LAM / (-dkm * CO2)
    dW = W(x, 0.05) - W0[0.05]; dWv = W(v, 0.05) - W0[0.05]
    table.append(dict(R=x["R"], lab=x["lab"], dcs=dcs, dpi=dpi, dkm=dkm, co2=-dkm * CO2,
                      dW=dW, dWvan=dWv, cost_parcel=cost_parcel, eur_t=eur_t,
                      km=x["km"] * P.LAM))
    print(f"  {x['R']:.2f} {x['lab']:8s} {dcs:+.4f}  {dpi:+.4f}   {dkm:+8.0f}   {-dkm*CO2:6.3f}   {dW:+.4f}    {dWv:+.4f}"
          f"        {cost_parcel:.3f}              {eur_t:,.0f}")
# the same table at exact radii (direct solves)
print("\n  exact radii:")
table_x = []
for Rq in (1.0, 2.0, 3.0, 4.0, 4.95):
    g = Stage2(P, alpha, Rq, "mandate", out_choice=True); e = g.pure_equilibria()[0]; o = g.out[e]
    v = outcome(P, alpha, Rq, ("E", "E"), ("D", "D"))
    lam = P.lam(Rq)
    dcs = o["cs"] - b0["cs"]; dpi = float(np.sum(o["profit"])) - b0["pi"]
    km = o["km_in"] + o["km_out"]; dkm = (km - b0["km"]) * P.LAM
    res = -(dcs + dpi); inz = lam * float(np.sum(o["s_in"]))
    dW = dcs + dpi - 0.05 * (km - b0["km"])
    dWv = (v["cs"] + float(np.sum(v["profit"])) - 0.05 * (v["km_in"] + v["km_out"])) - (b0["cs"] + b0["pi"] - 0.05 * b0["km"])
    row = dict(R=Rq, lab=label(e), dkm=dkm, co2=-dkm * CO2, dcs=dcs, dpi=dpi, dW=dW, dWvan=dWv,
               cost_parcel=res / inz, eur_t=res * P.LAM / (-dkm * CO2), p=o["p"].tolist(), s=o["s_in"].tolist(),
               damage_credit=-0.05 * (km - b0["km"]))
    table_x.append(row)
    print(f"  {Rq:.2f} {label(e)} km avoided {-dkm:7.0f}  tCO2 {-dkm*CO2:.2f}  dCS {100*dcs:+.2f}  dPi {100*dpi:+.2f}  dW {100*dW:+.2f}"
          f"  vans-only dW {100*dWv:+.2f}  cost/in-zone parcel {res/inz:.3f}  EUR/t {res*P.LAM/(-dkm*CO2):,.0f}"
          f"  prices {o['p'].round(3)} shares {o['s_in'].round(4)}")
OUT["A"] = dict(base=b0, W0=W0, path=path, van=van, table=table, table_exact=table_x)

# ------------------------------------------------------------------ B
hdr("B. break-even damage valuation; optimal radius as damage rises")
be = []
for x in path:
    num = (b0["cs"] + b0["pi"]) - (x["cs"] + x["pi"]); den = b0["km"] - x["km"]
    be.append(num / den if den > 0 else np.inf)
be = np.array(be); i = int(np.argmin(be))
print(f"smallest break-even damage over radii: {be[i]:.3f} EUR/vkm at R={path[i]['R']:.2f}"
      f" ({be[i]/0.05:.0f} times the Handbook value)")
for Rq in (1.0, 2.0, 3.0, 4.95):
    j = int(np.argmin([abs(z["R"] - Rq) for z in path]))
    print(f"   break-even at R={path[j]['R']:.2f}: {be[j]:.3f} EUR/vkm")
rstar = []
for phi in [0.05, 0.10, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0]:
    dW = np.array([W(x, phi) - (b0["cs"] + b0["pi"] - phi * b0["km"]) for x in path])
    k = int(np.argmax(dW)); Rs = 0.0 if dW[k] <= 0 else path[k]["R"]
    rstar.append((phi, Rs, float(max(dW[k], 0.0))))
    print(f"   phi_d={phi:5.2f}: R*={Rs:.2f}  gain={max(dW[k],0):.5f}")
fine = []
prev = None
for phi in np.round(np.arange(0.10, 3.001, 0.01), 3):
    dW = np.array([W(x, phi) - (b0["cs"] + b0["pi"] - phi * b0["km"]) for x in path])
    k = int(np.argmax(dW)); Rs = 0.0 if dW[k] <= 0 else path[k]["R"]
    fine.append((float(phi), Rs))
first_pos = next(f for f in fine if f[1] > 0)
at_reach = next(f for f in fine if f[1] > 3.4)
at_city = next(f for f in fine if f[1] > 4.9)
print(f"   optimal radius turns positive at phi_d={first_pos[0]:.2f} (R*={first_pos[1]:.2f});"
      f" reaches the bike range at phi_d={at_reach[0]:.2f}; reaches the whole city at phi_d={at_city[0]:.2f}")
OUT["B_fine"] = dict(first=first_pos, reach=at_reach, city=at_city)
OUT["B"] = dict(breakeven=be.tolist(), R=[z["R"] for z in path], rstar=rstar)

# ------------------------------------------------------------------ C
hdr("C. full-size electric vans (C_E = 200)")
Pf = P.with_(C_E=200.0)
g = Stage2(Pf, alpha, 0.0, "laissez", out_choice=True)
ne = g.pure_equilibria()[0]; of = g.out[ne]; bf = parts(of)
print(f"no-policy equilibrium: {label(ne)} citywide; profits {of['profit'].round(4)},"
      f" CS {of['cs']:.4f}, diesel vkm {bf['km']*P.LAM:.0f}/day, W {of['W']:.4f}"
      f" (all-diesel allocation: {o0['W']:.4f})")
swf = sweep(Pf, alpha, Rg[::5], "mandate", out_choice=True)
dmax = max(abs(r["eqs"][0]["W"] - of["W"]) for r in swf)
print(f"mandate at 20 radii: equilibria {sorted({r['eqs'][0]['lab'] for r in swf})},"
      f" largest |W(R) - W(no policy)| = {dmax:.2e}  -> the mandate does not bind")
# switching friction F on electric vans
def gain_F(F, phi=0.05, grid=Rg[4::5]):
    Pq = P.with_(C_E=200.0, F_E=F, phi_d=phi)
    g0 = Stage2(Pq, alpha, 0.0, "laissez", out_choice=True)
    e0 = g0.pure_equilibria()
    if len(e0) != 1:
        return None, None, None
    lab0 = label(e0[0]); W0q = g0.out[e0[0]]["W"]
    s = sweep(Pq, alpha, grid, "mandate", out_choice=True)
    best = max(((r["eqs"][0]["W"] - W0q, r["R"], r["eqs"][0]["lab"]) for r in s if r["n"]), key=lambda z: z[0])
    return lab0, best, W0q
print("\nper-parcel friction F on electric-van operation (fleet replacement, charging):")
fr = []
for F in np.round(np.arange(0.0, 0.1601, 0.01), 3):
    lab0, best, _ = gain_F(F)
    fr.append((float(F), lab0, best))
    print(f"   F={F:.2f}: no-policy eq {lab0}; best mandate gain {best[0]:+.5f} at R={best[1]:.2f} ({best[2]})")
# refine the two ends of the window
def nopol_is_D(F):
    g0 = Stage2(P.with_(C_E=200.0, F_E=F), alpha, 0.0, "laissez", out_choice=True)
    return label(g0.pure_equilibria()[0]) == "D-D" if len(g0.pure_equilibria()) == 1 else None
def nopol_lab(F):
    g0 = Stage2(P.with_(C_E=200.0, F_E=F), alpha, 0.0, "laissez", out_choice=True)
    return "/".join(sorted(label(e) for e in g0.pure_equilibria())) or "none"
Fs = np.arange(0.0, 0.1601, 0.0025)
labs = [nopol_lab(F) for F in Fs]
chg = [(Fs[i], Fs[i + 1], labs[i], labs[i + 1]) for i in range(len(Fs) - 1) if labs[i] != labs[i + 1]]
edges = []
for a, b, la, lb in chg:
    while b - a > 1e-5:
        m = 0.5 * (a + b)
        if nopol_lab(m) == la: a = m
        else: b = m
    edges.append((float(0.5 * (a + b)), la, lb)); print(f"   no-policy equilibrium changes at F = {0.5*(a+b):.4f}: {la} -> {lb}")
win = {}
for phi in (0.0069, 0.05, 0.10):
    Fd = edges[-1][0] + 1e-4               # just above: all-diesel no-policy equilibrium
    hi = Fd
    step = 0.0005
    while True:
        lab0, best, _ = gain_F(hi + step, phi)
        if best[0] <= 0: break
        hi += step
    win[phi] = (Fd, hi)
    print(f"   phi_d={phi}: a mandate raises welfare for F in ({Fd:.4f}, {hi+step:.4f}); width {hi+step-Fd:.4f} EUR/parcel")
for F in (0.083, 0.085, 0.087):
    for phi in (0.05, 0.10):
        lab0, best, _ = gain_F(F, phi)
        print(f"   F={F}: no-policy eq {lab0}; phi_d={phi}: best mandate gain {best[0]:+.5f} at R={best[1]:.2f} ({best[2]})")
print("   fine scan of the friction (EUR/parcel) at which a mandate raises welfare:")
scan = {}
for phi in (0.0069, 0.05, 0.10):
    good = []
    for F in np.round(np.arange(0.0790, 0.0961, 0.00025), 5):
        lab0, best, _ = gain_F(float(F), phi, grid=Rg[9::10])
        if best is not None and best[0] > 1e-7:
            good.append((float(F), lab0, best[0], best[1]))
    scan[str(phi)] = good
    if good:
        print(f"   phi_d={phi}: gains for F in [{good[0][0]:.5f}, {good[-1][0]:.5f}] ({len(good)} grid points);"
              f" no-policy equilibria there: {sorted({g[1] for g in good})}; largest gain {max(g[2] for g in good):.5f}")
    else:
        print(f"   phi_d={phi}: no friction level on the grid at which a mandate raises welfare")
OUT["C_scan"] = scan
OUT["C"] = dict(nopolicy=label(ne), W=of["W"], km=bf["km"], dmax=dmax, friction=fr, edges=edges,
                window={str(k): v for k, v in win.items()})

# ------------------------------------------------------------------ D
hdr("D. compliance architecture by e-van capacity")
reg = []
for CE in [32, 40, 48, 56, 64, 72, 80, 88, 92, 96, 120, 160, 200]:
    Pc = P.with_(C_E=float(CE))
    g0 = Stage2(Pc, alpha, 0.0, "laissez", out_choice=True); lab0 = "/".join(label(e) for e in g0.pure_equilibria())
    s = sweep(Pc, alpha, Rg, "mandate", out_choice=True)
    labs = [(r["R"], r["eqs"][0]["lab"] if r["n"] == 1 else f"n={r['n']}") for r in s]
    pts = []
    for i in range(len(labs) - 1):
        if labs[i][1] != labs[i + 1][1]:
            Rs, la, lb = bisect_switch(Pc, alpha, labs[i][0], labs[i + 1][0])
            pts.append((round(Rs, 4), la.split(":")[0], lb.split(":")[0]))
    W0c = g0.out[g0.pure_equilibria()[0]]["W"]
    dW3 = min(s, key=lambda r: abs(r["R"] - 3.0))["eqs"][0]["W"] - W0c
    prem = a_in(Pc, 3.0, 0, "E") - a_in(Pc, 3.0, 0, "D")
    reg.append(dict(CE=CE, nopolicy=lab0, first=labs[0][1], switches=pts, dW3=dW3, premium=prem))
    print(f"   C_E={CE:3d}: no-policy {lab0}; path starts {labs[0][1]}, switches {pts}; van premium at R=3 {prem:+.3f}; dW(R=3) {dW3:+.4f}")
OUT["D"] = reg
# capacity window in which a binding mandate raises welfare (Handbook damage)
def best_gain_C(CE, phi=0.05):
    Pc = P.with_(C_E=float(CE), phi_d=phi)
    g0 = Stage2(Pc, alpha, 0.0, "laissez", out_choice=True); e0 = g0.pure_equilibria()
    W0c = g0.out[e0[0]]["W"]
    s = sweep(Pc, alpha, Rg[4::5], "mandate", out_choice=True)
    return max(r["eqs"][0]["W"] - W0c for r in s), label(e0[0])
capwin = {}
for phi in (0.0069, 0.05, 0.10):
    a, b = 80.0, 93.0
    while b - a > 0.05:
        m = 0.5 * (a + b)
        if best_gain_C(m, phi)[0] > 1e-7: b = m
        else: a = m
    capwin[phi] = 0.5 * (a + b)
    print(f"   phi_d={phi}: a binding mandate raises welfare for C_E above {0.5*(a+b):.1f} (and below the private-parity capacity)")
OUT["D_capwin"] = {str(k): v for k, v in capwin.items()}
# raster of equilibrium architecture over (C_E, R) for the regime figure
CEs = np.arange(32, 101, 2.0); Rr = np.linspace(0.05, 4.95, 50)
raster = []
for CE in CEs:
    Pc = P.with_(C_E=float(CE))
    g0 = Stage2(Pc, alpha, 0.0, "laissez", out_choice=True); lab0 = "/".join(label(e) for e in g0.pure_equilibria())
    s = sweep(Pc, alpha, Rr, "mandate", out_choice=False)
    for r in s:
        raster.append((float(CE), r["R"], r["eqs"][0]["lab"] if r["n"] == 1 else f"n{r['n']}", lab0))
OUT["D_raster"] = raster
hubcap = max(x[0] for x in raster if "S" in x[2])
print(f"   largest capacity on the raster with hubs at some radius: {hubcap:.0f}")
OUT["D_hubcap"] = hubcap
print("   raster labels:", sorted({x[2] for x in raster}), "| no-policy:", sorted({x[3] for x in raster}))

# ------------------------------------------------------------------ E
hdr("E. fee at the common radius R = 3 (compact e-van)")
R0 = 3.0
gm = Stage2(P, alpha, R0, "mandate", out_choice=True); em = gm.pure_equilibria()[0]; om = gm.out[em]
print(f"mandate at R=3: {label(em)}, W = {om['W']:.5f} (no policy {o0['W']:.5f}),"
      f" diesel vkm {(om['km_in']+om['km_out'])*P.LAM:.0f}/day, in-zone diesel vkm 0")
taus = np.concatenate([np.linspace(0, 0.5, 11), np.linspace(0.6, 3.0, 25), np.linspace(3.25, 12, 36)])
fee = []
t0 = time.time()
for tau in taus:
    g = Stage2(P, alpha, R0, "fee", tau=float(tau), out_choice=False)
    eqs = g.pure_equilibria()
    for e in eqs[:1]:
        o = g.out[e]
        fee.append(dict(tau=float(tau), lab=label(e), n=len(eqs), W=o["W"], rev=o["rev"],
                        km=o["km_in"] + o["km_out"], km_in=o["km_in"], cs=o["cs"], pi=float(np.sum(o["profit"]))))
print(f"[{time.time()-t0:.0f}s] equilibria per fee level: {sorted({f['n'] for f in fee})}")
cur = None
for f in fee:
    if f["lab"] != cur:
        print(f"   tau={f['tau']:.2f}: {f['lab']}  W={f['W']:.5f} rev={f['rev']:.5f} in-zone diesel vkm={f['km_in']*P.LAM:.0f}/day total {f['km']*P.LAM:.0f}")
        cur = f["lab"]
# refine switching fee levels
def fee_lab(tau):
    g = Stage2(P, alpha, R0, "fee", tau=float(tau), out_choice=False)
    return "/".join(sorted(label(e) for e in g.pure_equilibria())) or "none"
sws = []
for i in range(len(fee) - 1):
    if fee[i]["lab"] != fee[i + 1]["lab"]:
        a, b = fee[i]["tau"], fee[i + 1]["tau"]; la = fee_lab(a)
        while b - a > 1e-3:
            m = 0.5 * (a + b)
            if fee_lab(m) == la: a = m
            else: b = m
        sws.append((0.5 * (a + b), la, fee_lab(b)))
        print(f"   architecture changes at tau = {0.5*(a+b):.3f}: {la} -> {fee_lab(b)}")
best = max(fee, key=lambda f: f["W"])
fp = [f for f in fee if abs(f["tau"] - 0.05) < 1e-9][0]
print(f"best fee: tau*={best['tau']:.2f} ({best['lab']}), W={best['W']:.5f};"
      f"  fee at tau=0: W={fee[0]['W']:.5f} (through-traffic exclusion only; no policy {o0['W']:.5f})")
print(f"Pigouvian fee tau=phi_d=0.05: {fp['lab']}, W={fp['W']:.5f}, revenue {fp['rev']:.5f}"
      f" ({fp['rev']/(P.lam(R0)):.4f} per in-zone parcel potential), in-zone diesel vkm {fp['km_in']*P.LAM:.0f}/day"
      f" versus {fee[0]['km_in']*P.LAM:.0f} at tau=0")
last = fee[-1]
print(f"plateau: W_fee(tau={last['tau']:.1f}) - W_mandate = {last['W']-om['W']:+.2e} ({last['lab']})")
OUT["E"] = dict(mandate=dict(lab=label(em), W=om["W"], km=om["km_in"] + om["km_out"]), fee=fee, switches=sws,
                best=best, pigou=fp, W0=o0["W"])

# common-abatement comparison: mandate radius r versus fee level on the R=3 zone
print("\ncommon abatement (total diesel vkm avoided per day, relative to no policy):")
ab_m = [(x["R"], (b0["km"] - x["km"]) * P.LAM, x["cs"] + x["pi"] - (b0["cs"] + b0["pi"])) for x in path if x["R"] <= 3.0 + 1e-9]
ab_f = [(f["tau"], (b0["km"] - f["km"]) * P.LAM, f["cs"] + f["pi"] + f["rev"] - (b0["cs"] + b0["pi"]), f["lab"]) for f in fee]
for tgt in (25, 50, 100, 150, 200):
    m = min(ab_m, key=lambda z: abs(z[1] - tgt)); f = [z for z in ab_f if z[1] >= tgt]
    fs = f"fee tau={f[0][0]:.2f} ({f[0][3]}) abates {f[0][1]:.0f}, surplus change {f[0][2]:+.5f}" if f else "not reached by the fee"
    print(f"   target {tgt:3d} vkm/day: mandate radius {m[0]:.2f} abates {m[1]:.0f}, surplus change {m[2]:+.5f};  {fs}")
OUT["E"]["abate_m"] = ab_m; OUT["E"]["abate_f"] = ab_f
json.dump(OUT, open("out/policy.json", "w"), indent=1, default=float)
print("\nwrote out/policy.json")
