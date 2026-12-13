"""Section 6.1-6.3: calibration, no-policy benchmark, the mandate path
with the full stage-2 action set, and the hypotheses of the theory.

Run:  python3 sec6_baseline.py           (about one minute on 2 cores)
Writes out/baseline.json with every number quoted in the paper.
"""
import json, os, sys, time
import numpy as np
from zez_run import *

os.makedirs("out", exist_ok=True)
OUT = {}
P = Params()
alpha = calibrate_alpha(P)
sq = np.sqrt(P.dbar)

def hdr(t):
    print("=" * 74); print(t); print("=" * 74)

# ------------------------------------------------------------------ 1
hdr("1. primitives and derived quantities")
print(f"LAM = {P.LAM:.0f} parcels/day, dbar = {P.dbar:.1f} /km2/day")
gl = {t: P.gam(t) for t in "DEB"}; gh = {t: P.gam(t, 'lh') for t in "DE"}
print("generalised cost per km, local :", {k: round(v, 4) for k, v in gl.items()})
print("generalised cost per km, l-haul:", {k: round(v, 4) for k, v in gh.items()})
print("h (EUR/parcel) D,E,S:", round(P.h('D'), 4), round(P.h('E'), 4), round(P.h('S'), 4))
print("b (routing) D,E,S   :", round(P.b('D'), 4), round(P.b('E'), 4), round(P.b('S'), 4))
print(f"hub facility cost f_s = {P.f_s:.2f} EUR/day")
OUT["prim"] = dict(LAM=P.LAM, dbar=P.dbar, gam_loc=gl, gam_lh=gh,
                   h=dict(D=P.h('D'), E=P.h('E'), S=P.h('S')),
                   b=dict(D=P.b('D'), E=P.b('E'), S=P.b('S')), f_s=P.f_s)
print("\ngeometry (km): carrier 1 / carrier 2")
geo = []
for R in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
    row = dict(R=R)
    for j in range(2):
        li = legs_in(P, max(R, 1e-6), j); lo = legs_out(P, R, j, "D"); ls = legs_out(P, R, j, "E")
        row[f"in{j+1}"] = li; row[f"outD{j+1}"] = lo; row[f"outE{j+1}"] = ls
        row[f"din{j+1}"] = d_in(P, R, j)
    n = n_hubs(P, R) if R > 0 else 0
    if n:
        row["N"] = n; row["dB"] = d_B(P, R)
        row["dT1"] = legs_T(P, R, 0); row["dT2"] = legs_T(P, R, 1)
    geo.append(row)
    print(f"  R={R:.0f}: in-zone stem {row['in1'][0]:.3f}/{row['in2'][0]:.3f}"
          f" (in-city {row['in1'][1]:.3f}/{row['in2'][1]:.3f});"
          f" annulus diesel {row['outD1'][0]:.3f}/{row['outD2'][0]:.3f},"
          f" straight {row['outE1'][0]:.3f}/{row['outE2'][0]:.3f};"
          + (f" N={n}, d_B={row['dB']:.3f}, feeder {row['dT1'][0]:.3f}/{row['dT2'][0]:.3f}" if n else ""))
OUT["geometry"] = geo

# ------------------------------------------------------------------ 2
hdr("2. baseline calibration (no zone, all diesel)")
o0 = outcome(P, alpha, 0.0, ("D", "D"), ("D", "D"))
A0, B0 = reduced(P, alpha, 0.0, ("D", "D"), ("D", "D"))
print("alpha =", alpha.round(4), " A0 =", A0.round(4), " B0 =", B0.round(5))
print("prices =", o0["p"].round(3), " shares =", o0["s_out"].round(4),
      " pickup =", round(1 - o0["s_out"].sum(), 4))
print("profits =", o0["profit"].round(4), " CS =", round(o0["cs"], 4), " W0 =", round(o0["W"], 4))
print(f"diesel vkm per parcel potential = {o0['km_out']:.5f}  -> {o0['km_out']*P.LAM:.0f} km/day")
sub0 = make_sub(P, alpha, 0.0, ("D", "D"), ("D", "D"))
found = multistart(P, sub0, n=40)
print(f"global best-response iteration from 40 random starts: {len(found)} equilibrium")
OUT["base"] = dict(alpha=alpha.tolist(), A0=A0.tolist(), B0=B0.tolist(), p=o0["p"].tolist(),
                   s=o0["s_out"].tolist(), profit=o0["profit"].tolist(), cs=o0["cs"],
                   W0=o0["W"], km=o0["km_out"], n_eq=len(found))
# tour-time check (A3)
tt = {}
for tag, C, tech in (("diesel van", P.C_D, "D"), ("compact e-van", 48.0, "E"), ("full-size e-van", 200.0, "E")):
    s1 = o0["s_out"][1]                        # smaller carrier: longest inter-stop distance
    local_km = C * P.kap * P.k / np.sqrt(P.dbar * s1)
    L, Lc = legs_in(P, 3.0, 1)
    t = C * P.stop_h + local_km / P.v_loc + 2 * ((L - Lc) / P.v_lh + Lc / P.v_loc)
    tt[tag] = t
    print(f"  tour time {tag}: {t:.2f} h (stops {C:.0f}, local {local_km:.1f} km)")
OUT["tour_time"] = tt

# ------------------------------------------------------------------ 3
hdr("3. no-policy technology equilibrium (A12) by e-van class")
Rg = np.linspace(0.05, P.Rbar - 0.05, 100)
nopol = {}
for tag, CE in (("compact", 48.0), ("fullsize", 200.0)):
    Pc = P.with_(C_E=CE)
    g = Stage2(Pc, alpha, 0.0, "laissez", out_choice=True)
    ne0 = [label(e) for e in g.pure_equilibria()]
    sw = sweep(Pc, alpha, Rg, "laissez", out_choice=True)
    labs = sorted({"/".join(sorted(str(e["prof"]) for e in r["eqs"])) for r in sw})
    print(f"{tag} (C_E={CE:.0f}): no-zone technology game NE = {ne0};"
          f" profits {dict((label(k), v['profit'].round(4).tolist()) for k, v in g.out.items())}")
    print(f"   laissez-faire game with a designated zone, full set, 100 radii: equilibria = {labs}")
    nopol[tag] = dict(ne0=ne0, zone=labs,
                      profits={label(k): v["profit"].tolist() for k, v in g.out.items()})
# private-parity capacity: smallest C_E at which all-electric is the no-policy equilibrium
def nopol_label(CE):
    g = Stage2(P.with_(C_E=CE), alpha, 0.0, "laissez", out_choice=True)
    return "/".join(sorted(label(e) for e in g.pure_equilibria()))
lo, hi = 48.0, 200.0
seq = [(c, nopol_label(c)) for c in np.arange(48, 201, 4.0)]
chg = [(seq[i][0], seq[i + 1][0], seq[i][1], seq[i + 1][1]) for i in range(len(seq) - 1) if seq[i][1] != seq[i + 1][1]]
print("no-policy equilibrium along C_E:", chg)
thr = []
for a, b, la, lb in chg:
    while b - a > 0.01:
        m = 0.5 * (a + b)
        if nopol_label(m) == la: a = m
        else: b = m
    thr.append((round(0.5 * (a + b), 2), la, lb))
print("refined capacity thresholds:", thr)
nopol["capacity_thresholds"] = thr
OUT["nopolicy"] = nopol

# ------------------------------------------------------------------ 4
hdr("4. mandate: full stage-2 set {E,S,X} x out-of-zone {D,E}, 100 radii")
t0 = time.time()
sw = sweep(P, alpha, Rg, "mandate", out_choice=True)
print(f"[{time.time()-t0:.0f}s] all stage-3 solves converged: {all(r['allok'] for r in sw)}")
print("number of pure architecture equilibria per radius:", sorted({r["n"] for r in sw}))
segs = path_segments(sw); print("path on grid:", segs)
sw_pts = []
labs = [ne_labels(P, alpha, r["R"])[0] for r in sw]
for i in range(len(sw) - 1):
    if labs[i] != labs[i + 1]:
        Rs, la, lb = bisect_switch(P, alpha, sw[i]["R"], sw[i + 1]["R"])
        sw_pts.append(dict(R=Rs, frm=la, to=lb))
        print(f"  switch at R = {Rs:.4f} km (tolerance 1e-4): {la} -> {lb}")
OUT["switch"] = sw_pts
# exit margins and deviation margins along the path
mins = dict(exit1=np.inf, exit2=np.inf, any=np.inf)
rows = []
for r in sw:
    R = r["R"]; lab, g, eqs = ne_labels(P, alpha, R)
    e = eqs[0]; o = g.out[e]
    ex1 = max(g.out[(a, e[1])]["profit"][0] for a in g.acts if a[0] == "X")
    ex2 = max(g.out[(e[0], a)]["profit"][1] for a in g.acts if a[0] == "X")
    m = g.margin(e)
    mins["exit1"] = min(mins["exit1"], o["profit"][0] - ex1)
    mins["exit2"] = min(mins["exit2"], o["profit"][1] - ex2)
    mins["any"] = min(mins["any"], m)
    rows.append(dict(R=R, lab=lab, p=o["p"].tolist(), s=o["s_in"].tolist(), profit=o["profit"].tolist(),
                     exit=[ex1, ex2], margin=m, W=o["W"], km=o["km_in"] + o["km_out"], cs=o["cs"]))
rel = [min((x["profit"][j] - x["exit"][j]) / P.lam(x["R"]) for x in rows) for j in range(2)]
print(f"gain from serving over the best exit deviation, per unit of in-zone demand: at least {rel[0]:.3f} (carrier 1), {rel[1]:.3f} (carrier 2) EUR")
mins["rel"] = rel
print(f"smallest gain from serving over the best exit deviation: carrier 1 {mins['exit1']:.4f},"
      f" carrier 2 {mins['exit2']:.4f} (EUR per parcel potential)")
print(f"smallest loss from any unilateral deviation along the path: {mins['any']:.2e}")
r3 = [x for x in rows if abs(x["R"] - 3.0) < 0.03][0]
print(f"at R={r3['R']:.2f} ({r3['lab']}): serving profits {np.round(r3['profit'],4)}, best exit payoffs {np.round(r3['exit'],4)}")
xeq = [r["R"] for r in sw if any("X" in e["lab"] for e in r["eqs"])]
print("radii with an equilibrium involving exit:", xeq)
OUT["path"] = rows; OUT["exit_margin"] = mins

# ------------------------------------------------------------------ 5
hdr("5. hypotheses of Theorem 2 / Propositions 2-3 along the equilibrium path")
ok = dict(sigma=True, phi=True, N=True)
hyp = []
for x in rows:
    R = x["R"]; pin = tuple(x["lab"].split(":")[0].split("-")); pout = tuple(x["lab"].split(":")[1])
    if "X" in pin: continue
    q = theory_quantities(P, alpha, R, pin, pout)
    ok["sigma"] &= bool(np.all(q["s"] >= q["sigma"])); ok["phi"] &= bool(q["Phi"] < q["s"].sum() < 1)
    ok["N"] &= bool(q["N"][0] > q["N"][1])
    hyp.append(dict(R=R, lab=x["lab"], sigma=q["sigma"].tolist(), N=q["N"].tolist(), Phi=q["Phi"],
                    u=q["u"].tolist(), dHdR=q["dHdR"], burden=q["burden"], agg=q["agg"], conc=q["conc"]))
print("s_i >= sigma_i:", ok["sigma"], "| Phi' < sum s < 1:", ok["phi"], "| N1 > N2:", ok["N"])
print("sigma_i range:", f"{min(min(h['sigma']) for h in hyp):.2e} .. {max(max(h['sigma']) for h in hyp):.2e}")
for Rq in (0.3, 1.0, 1.5, 2.0, 2.2, 3.0, 4.0):
    h = min(hyp, key=lambda z: abs(z["R"] - Rq))
    pin = tuple(h["lab"].split(":")[0].split("-")); pout = tuple(h["lab"].split(":")[1])
    fd = conc_fd(P, alpha, h["R"], pin, pout)
    print(f"  R={h['R']:.2f} {h['lab']}: u=({h['u'][0]:+.5f},{h['u'][1]:+.5f}) dH/dR={h['dHdR']:+.5f}"
          f" burden={h['burden']:+.5f} aggregate={h['agg']:+.5f} dln(s1/s2)/dR={h['conc']:+.5f} (finite diff {fd:+.5f})")
    h["conc_fd"] = fd
OUT["hyp"] = hyp
# van-compliance counterfactual branch (E-E at every radius) for the concentration comparison
van = []
for R in (1.0, 2.0, 3.0, 4.0):
    q = theory_quantities(P, alpha, R, ("E", "E"), ("D", "D"))
    van.append(dict(R=R, u=q["u"].tolist(), conc=q["conc"], dHdR=q["dHdR"], burden=q["burden"], agg=q["agg"]))
    print(f"  van branch E-E at R={R}: u=({q['u'][0]:+.5f},{q['u'][1]:+.5f}) dH/dR={q['dHdR']:+.5f} conc={q['conc']:+.5f}")
okv = True
for R in np.linspace(0.1, 4.9, 49):
    q = theory_quantities(P, alpha, float(R), ("E", "E"), ("D", "D"))
    okv &= bool(q["u"][1] >= q["u"][0] >= 0) and bool(q["N"][0] > q["N"][1]) and bool(q["conc"] > 0)
print("  van branch, 49 radii: u2 >= u1 >= 0, N1 > N2 and concentration derivative positive:", okv)
OUT["van_branch"] = van; OUT["van_ok"] = okv

# ------------------------------------------------------------------ 5b
hdr("5b. decomposition of the compliance premium per in-zone parcel at R = 3")
dec = {}
s_eq = o0["s_out"]
for j in range(2):
    Lg = legs_in(P, 3.0, j)
    for tag, Pq in (("compact", P), ("fullsize", P.with_(C_E=200.0)), ("compact, time costs x1.3", P.with_(wage_scale=1.3))):
        sD, sE = Pq.stem_cost("D", Lg), Pq.stem_cost("E", Lg)
        dh = Pq.h("E") - Pq.h("D")
        op = 2 * (sE - sD) / Pq.C_D
        cap = 2 * sE * (1 / Pq.C_E - 1 / Pq.C_D)
        rout = (Pq.b("E") - Pq.b("D")) / np.sqrt(Pq.dbar * s_eq[j])
        dec[f"{tag}|{j+1}"] = dict(dh=dh, op=op, cap=cap, rout=rout, total=dh + op + cap + rout)
        print(f"  carrier {j+1}, {tag}: stop-time {dh:+.4f}, operating cost at equal capacity {op:+.4f},"
              f" capacity {cap:+.4f}, routing {rout:+.4f}  => premium {dh+op+cap+rout:+.4f} EUR/parcel")
    aS = a_in(P, 3.0, j, "S"); aD = a_in(P, 3.0, j, "D")
    rS = (P.b("S") - P.b("D")) / np.sqrt(P.dbar * s_eq[j])
    kS = K_hub(P, 3.0, j, np.array(P.s_target)) / (P.lam(3.0) * s_eq[j])
    dec[f"hub|{j+1}"] = dict(da=aS - aD, rout=rS, cover=kS, total=aS - aD + rS + kS)
    print(f"  carrier {j+1}, hubs: handling and stems {aS-aD:+.4f}, routing {rS:+.4f}, coverage {kS:+.4f}"
          f"  => premium {aS-aD+rS+kS:+.4f} EUR/parcel")
OUT["premium"] = dec

# ------------------------------------------------------------------ 6
hdr("6. stage-3 continuation subgames: multistart search for multiple price equilibria")
ms = []
for R in (0.3, 1.0, 2.2, 3.0, 4.0):
    acts = ["E", "X"] + (["S"] if n_hubs(P, R) is not None else [])
    for a1 in acts:
        for a2 in acts:
            sub = make_sub(P, alpha, R, (a1, a2), ("D", "D"))
            found = multistart(P, sub, n=20, seed=11)
            ms.append(dict(R=R, prof=f"{a1}-{a2}", n=len(found)))
print("profiles checked:", len(ms), "| number of price equilibria found per subgame:", sorted({m["n"] for m in ms}))
OUT["multistart"] = ms

json.dump(OUT, open("out/baseline.json", "w"), indent=1, default=float)
print("\nwrote out/baseline.json")
