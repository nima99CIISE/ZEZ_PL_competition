"""Welfare gradient with radius-dependent geometry (response to R3.6).

Checks, at the Dutch calibration, the identity

  dW/dR = lam'(R) Delta_R(s)                                  (coverage)
          - lam sum_i s_i da_i^theta/dR                        (in-zone geometry)
          - (1-lam) sum_i s_i [da_i^o/dR + phi e-km term]      (annulus geometry)
          - sum_i K_i'(R)                                      (coverage cost)
          + sum_i omega_i ds_i/dR                              (equilibrium response)

against central finite differences of equilibrium welfare, on the van
branch (E-E) and on the hub branch (S-S, inside a constant hub count),
and reports how far the frozen-response appraisal is from affine in
lambda once stems vary with the radius.

Run:  python3 sec5c_gradient.py
"""
import json, os
import numpy as np
from zez_run import *

os.makedirs("out", exist_ok=True)
P = Params(); alpha = calibrate_alpha(P)
sq = np.sqrt(P.dbar); beta = P.beta; phi = P.phi_d

def pieces(R, pin, h=1e-5):
    pout = ("D", "D")
    o = outcome(P, alpha, R, pin, pout)
    s = o["s_out"]; p = o["p"]; lam = P.lam(R); dlam = 2 * R / P.Rbar**2
    a_th = np.array([a_in(P, R, j, pin[j]) for j in range(2)])
    a_o = np.array([a_out(P, R, j, "D") for j in range(2)])
    b_th = np.array([b_in(P, pin[j]) for j in range(2)])
    bD = P.b("D")
    ro = np.array([r_out(P, R, j) for j in range(2)])
    m_o = s * 2 * ro / P.C_D + P.kap * P.k * np.sqrt(s) / sq          # out-zone diesel km per unit mass
    Delta = np.sum(phi * m_o - (a_th - a_o) * s - (b_th - bD) * np.sqrt(s) / sq)
    # geometry derivatives
    d = lambda f: (f(R + h) - f(R - h)) / (2 * h)
    da_th = np.array([d(lambda x, j=j: a_in(P, x, j, pin[j])) for j in range(2)])
    da_o = np.array([d(lambda x, j=j: a_out(P, x, j, "D")) for j in range(2)])
    dro = np.array([d(lambda x, j=j: r_out(P, x, j)) for j in range(2)])
    sref = np.array(P.s_target)
    dK = sum(d(lambda x, j=j: K_hub(P, x, j, sref)) for j in range(2) if pin[j] == "S")
    cover = dlam * Delta
    geo_in = -lam * np.sum(s * da_th)
    geo_out = -(1 - lam) * np.sum(s * (da_o + phi * 2 * dro / P.C_D))
    # equilibrium response
    A, B = reduced(P, alpha, R, pin, pout)
    MC = A + B / (2 * np.sqrt(s))
    dm_o = 2 * ro / P.C_D + P.kap * P.k / (2 * np.sqrt(s) * sq)
    omega = (p - MC) - phi * (1 - lam) * dm_o
    s2 = outcome(P, alpha, R + h, pin, pout)["s_out"]; s1 = outcome(P, alpha, R - h, pin, pout)["s_out"]
    ds = (s2 - s1) / (2 * h)
    resp = np.sum(omega * ds)
    W2 = outcome(P, alpha, R + h, pin, pout)["W"]; W1 = outcome(P, alpha, R - h, pin, pout)["W"]
    fd = (W2 - W1) / (2 * h)
    tot = cover + geo_in + geo_out - dK + resp
    return dict(R=R, prof="-".join(pin), cover=cover, geo_in=geo_in, geo_out=geo_out, dK=-dK,
                resp=resp, total=tot, fd=fd, omega=omega.tolist(), Delta=Delta)

rows = []
print("  R   prof   coverage   in-zone geo  annulus geo   -K'      response    total      finite diff   error")
for R, pin in ((1.0, ("E", "E")), (3.0, ("E", "E")), (4.0, ("E", "E")), (1.0, ("S", "S")), (2.2, ("S", "S")), (3.0, ("S", "S"))):
    q = pieces(R, pin); rows.append(q)
    print(f"  {R:.1f}  {q['prof']}  {q['cover']:+.6f}  {q['geo_in']:+.6f}  {q['geo_out']:+.6f}  {q['dK']:+.6f}"
          f"  {q['resp']:+.6f}  {q['total']:+.6f}  {q['fd']:+.6f}  {abs(q['total']-q['fd']):.1e}")

# frozen-response appraisal: how far from affine in lambda?
o0 = outcome(P, alpha, 0.0, ("D", "D"), ("D", "D")); s0 = o0["s_out"]
def frozen(R):
    lam = P.lam(R)
    aE = np.array([a_in(P, R, j, "E") for j in range(2)]); ao = np.array([a_out(P, R, j, "D") for j in range(2)])
    cost = np.sum((lam * aE + (1 - lam) * ao) * s0 + (lam * P.b("E") + (1 - lam) * P.b("D")) * np.sqrt(s0) / sq)
    ro = np.array([r_out(P, R, j) for j in range(2)])
    km = (1 - lam) * np.sum(s0 * 2 * ro / P.C_D + P.kap * P.k * np.sqrt(s0) / sq)
    return -cost - phi * km
Rs = np.linspace(0.0, P.Rbar, 51); lam = (Rs / P.Rbar) ** 2
Wf = np.array([frozen(max(R, 1e-6)) for R in Rs]); Wf -= Wf[0]
chord = lam * Wf[-1]
dev = np.max(np.abs(Wf - chord)); 
print(f"\nfrozen-response appraisal (van compliance, exact geometry): end value {Wf[-1]:+.5f};"
      f" largest deviation from the chord in lambda {dev:.5f} ({100*dev/abs(Wf[-1]):.1f} percent of the end value);"
      f" maximiser at R = {Rs[int(np.argmax(Wf))]:.2f}")
print(f"in-zone stem, carrier 1: {r_in(P,1e-6,0):.3f} km at R=0, {r_in(P,3.0,0):.3f} at R=3, {r_in(P,5.0,0):.3f} at R=5")
json.dump(dict(rows=rows, frozen=dict(R=Rs.tolist(), W=Wf.tolist(), dev=dev)), open("out/gradient.json", "w"), indent=1, default=float)
