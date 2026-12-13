"""Full serving-branch verification over the rigorous interval (1, Hbar]
for cases U, U2, T. Hbar = 1 + sum_i exp(alpha_i - beta*A_i - 1) bounds
any serving equilibrium (p_i >= A_i + 1/beta at equilibrium)."""
import numpy as np
from scipy.optimize import brentq

cases = {
 "U":  dict(beta=1.226, alpha=np.array([1.5,1.2]),  A=np.array([1.8,2.0]), B=np.array([0.22,0.25]), pbar=12.0),
 "U2": dict(beta=1.226, alpha=np.array([5.6,5.1]),  A=np.array([1.8,2.0]), B=np.array([0.22,0.25]), pbar=15.0),
 "T":  dict(beta=1.226, alpha=np.array([5.6,5.1,4.7]), A=np.array([1.8,2.0,2.1]), B=np.array([0.22,0.25,0.28]), pbar=15.0),
}
for name,c in cases.items():
    beta,alpha,A,B,pbar = c['beta'],c['alpha'],c['A'],c['B'],c['pbar']
    n=len(alpha)
    sigma=(beta*B/4)**2
    shat=np.array([brentq(lambda s,b=b: np.sqrt(s)-(beta*b/4)*(1-s)**2,1e-14,1-1e-9) for b in B])
    Hbar=1+np.exp(alpha-beta*A-1).sum()
    def F(i,x,H):
        s=x/H
        return (alpha[i]-np.log(x))/beta - A[i] - (B[i]/2)*np.sqrt(H/x) - H/(beta*(H-x))
    def branch_root(i,H):
        ss=np.linspace(shat[i]*1.0001,0.995,3000); xs=ss*H
        vals=np.array([F(i,x,H) for x in xs]); sg=np.where(np.diff(np.sign(vals)))[0]
        if len(sg)==0: return None
        return brentq(lambda x: F(i,x,H), xs[sg[-1]], xs[sg[-1]+1])
    def dpsi(i,x,H):
        s=x/H; N=s/(beta*(1-s)**2)-B[i]/(4*np.sqrt(s)); return s*N/(1/beta+N)
    # scan
    Hg=np.linspace(1.02,Hbar,250)
    min_gap=np.full(n,1e9); min_ptw=1e9; exists=[]; fixpts=[]
    for H in Hg:
        roots=[branch_root(i,H) for i in range(n)]
        if any(r is None for r in roots): exists.append(False); continue
        exists.append(True)
        s=np.array([roots[i]/H for i in range(n)])
        min_gap=np.minimum(min_gap,s-sigma)
        for i in range(n): min_ptw=min(min_ptw, s[i]-dpsi(i,roots[i],H))
        g=1+sum(roots)-H
        fixpts.append((H,g))
    # locate fixed point + Phi' there
    gs=np.array(fixpts); sign=np.where(np.diff(np.sign(gs[:,1])))[0]
    def gfun(H):
        roots=[branch_root(i,H) for i in range(n)]
        return 1+sum(roots)-H
    Hstar=brentq(gfun, gs[sign[0],0], gs[sign[0]+1,0])
    roots=[branch_root(i,Hstar) for i in range(n)]
    phip=sum(dpsi(i,roots[i],Hstar) for i in range(n))
    frac=np.mean(exists)
    print(f"case {name}: Hbar={Hbar:.2f}  branch exists on {frac*100:.0f}% of (1,Hbar] grid")
    print(f"   H*={Hstar:.3f}  Phi'(H*)={phip:.4f}  min(s-sigma) over branch={min_gap.round(4)}  min(s - dpsi) = {min_ptw:.4f}")
    print(f"   #fixed points found on branch: {len(sign)}")
