"""Writes the data files behind the figures of Section 6 from the JSON
records produced by sec6_baseline.py and sec6_policy.py.

Run:  python3 sec6_figdata.py [output directory]
"""
import json, os, sys
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "figdata"
os.makedirs(out, exist_ok=True)
B = json.load(open("out/baseline.json")); Pj = json.load(open("out/policy.json"))

# Figure: equilibrium path (prices, shares) by radius
with open(f"{out}/path.dat", "w") as f:
    f.write("R p1 p2 s1 s2 s0 ratio arch\n")
    code = {"E-E": 0, "S-E": 1, "S-S": 2}
    for x in B["path"]:
        lab = x["lab"].split(":")[0]
        s1, s2 = x["s"]
        f.write(f"{x['R']:.4f} {x['p'][0]:.5f} {x['p'][1]:.5f} {s1:.6f} {s2:.6f} {1-s1-s2:.6f} {s1/s2:.6f} {code.get(lab, 9)}\n")

# Figure: welfare change by radius, three damage values, equilibrium path and van branch
A = Pj["A"]; b0 = A["base"]
with open(f"{out}/welfare.dat", "w") as f:
    f.write("R dWlow dWmid dWhigh dWvan dkm\n")
    for x, v in zip(A["path"], A["van"]):
        row = [x["R"]]
        for phi in (0.0069, 0.05, 0.10):
            row.append(100 * ((x["cs"] + x["pi"] - phi * x["km"]) - (b0["cs"] + b0["pi"] - phi * b0["km"])))
        row.append(100 * ((v["cs"] + v["pi"] - 0.05 * v["km"]) - (b0["cs"] + b0["pi"] - 0.05 * b0["km"])))
        row.append((b0["km"] - x["km"]) * 62874.97)
        f.write(" ".join(f"{z:.5f}" for z in row) + "\n")

# Figure: break-even damage by radius
with open(f"{out}/breakeven.dat", "w") as f:
    f.write("R be\n")
    for R, be in zip(Pj["B"]["R"], Pj["B"]["breakeven"]):
        if R >= 0.3:
            f.write(f"{R:.4f} {be:.5f}\n")

# Figure: architecture regime map over (e-van capacity, radius)
code = {"E-E": 0, "S-E": 1, "E-S": 2, "S-S": 3}
for lab in code:
    with open(f"{out}/regime_{lab.replace('-', '')}.dat", "w") as f:
        f.write("R CE\n")
        for CE, R, l, nop in Pj["D_raster"]:
            if l == lab and nop == "D-D":
                f.write(f"{R:.3f} {CE:.1f}\n")
with open(f"{out}/regime_vol.dat", "w") as f:
    f.write("R CE\n")
    for CE, R, l, nop in Pj["D_raster"]:
        if nop != "D-D":
            f.write(f"{R:.3f} {CE:.1f}\n")

# Figure: fee curve at R = 3
with open(f"{out}/fee.dat", "w") as f:
    f.write("tau dW kmin rev\n")
    W0 = Pj["E"]["W0"]
    for x in Pj["E"]["fee"]:
        if x["tau"] <= 1.5:
            f.write(f"{x['tau']:.4f} {100*(x['W']-W0):.5f} {x['km_in']*62874.97:.2f} {100*x['rev']:.5f}\n")
print("wrote", sorted(os.listdir(out)))
