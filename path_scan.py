"""Theorem-2 hypothesis verification along the full aggregate path (case U2).
For H on a generous interval, solve each carrier's concave-branch FOC root
x_i = psi_i(H), and report:
  min_H [s_i(H) - sigma_i], max_H Phi'(H),
  min_H [branch payoff - sup payoff over convex branch/cap region].
"""
import numpy as np
from scipy.optimize import brentq

beta=1.226; alpha=np.array([5.6,5.1]); A=np.array([1.8,2.0]); B=np.array([0.22,0.25]); pbar=15.0
sigma=(beta*B/4)**2
# s_hat: sqrt(s)=(betaB/4)(1-s)^2
shat=np.array([brentq(lambda s: np.sqrt(s)-(beta*b/4)*(1-s)**2,1e-12,1-1e-9) for b in B])

def F(i,x,H):
    s=x/H
    return (alpha[i]-np.log(x))/beta - A[i] - (B[i]/2)*np.sqrt(H/x) - H/(beta*(H-x))

def branch_root(i,H):
    """concave-branch root: largest root of F(.,H) with s>shat; None if none."""
    # scan s in (shat,0.995)
    ss=np.linspace(shat[i]*1.001,0.995,4000)
    xs=ss*H
    vals=np.array([F(i,x,H) for x in xs])
    sign=np.where(np.diff(np.sign(vals)))[0]
    if len(sign)==0: return None
    k=sign[-1]
    return brentq(lambda x: F(i,x,H), xs[k], xs[k+1])

def dpsi_dH(i,x,H):
    s=x/H
    N = s/(beta*(1-s)**2) - B[i]/(4*np.sqrt(s))
    return s*N/(1/beta+N)

# equilibrium H (from U2): solve Phi(H)=H
def Phi(H):
    tot=1.0
    for i in range(2):
        r=branch_root(i,H)
        if r is None: return None
        tot+=r
    return tot
Hstar=brentq(lambda H: Phi(H)-H, 1.5, 40)
print(f"equilibrium aggregate H*={Hstar:.4f}")

Hgrid=np.linspace(1.3, 3.0*Hstar, 200)
min_gap=np.full(2,1e9); max_phip=-1e9; min_dom=np.full(2,1e9)
exists_all=True
for H in Hgrid:
    roots=[branch_root(i,H) for i in range(2)]
    if any(r is None for r in roots): exists_all=False; continue
    s=np.array([roots[i]/H for i in range(2)])
    min_gap=np.minimum(min_gap, s-sigma)
    phip=sum(dpsi_dH(i,roots[i],H) for i in range(2))
    max_phip=max(max_phip,phip)
    # withdrawal-domination margin: given rival attractions x_j implied by roots,
    # compare branch payoff vs sup payoff for s<=shat (incl. cap region)
    for i in range(2):
        j=1-i
        D=1+roots[j]  # rival attraction + outside
        def payoff_at_s(s_):
            p=(alpha[i]-np.log(D*s_/(1-s_)))/beta
            if p<0 or p>pbar: return -1e9
            return s_*(p-A[i])-B[i]*np.sqrt(s_)
        sb=roots[i]/H
        # note: with rival fixed at D, carrier i's share given own p: recompute branch payoff consistently
        pi_branch=payoff_at_s(min(max(roots[i]/(D+roots[i])*(D+roots[i])/H,1e-9),0.99)) # use s=x/(D+x)? consistent low-dim: use s from D:
        # cleaner: s consistent with rival-fixed problem: s = x/(D+x)
        s_cons=roots[i]/(D+roots[i])
        pi_branch=payoff_at_s(s_cons)
        low=np.linspace(1e-6,shat[i],300)
        pi_low=max(payoff_at_s(s_) for s_ in low)
        # cap payoff: p=pbar
        x_cap=np.exp(alpha[i]-beta*pbar); s_cap=x_cap/(D+x_cap)
        pi_cap=s_cap*(pbar-A[i])-B[i]*np.sqrt(s_cap)
        min_dom[i]=min(min_dom[i], pi_branch-max(pi_low,pi_cap))
print(f"branch exists on entire grid: {exists_all}")
print(f"min over H of (s_i - sigma_i): {min_gap.round(5)}  (both > 0 required)")
print(f"max over H of Phi'(H): {max_phip:.5f}  (< 1 required)")
print(f"min over H of withdrawal-domination margin: {min_dom.round(5)}  (> 0 required)")
