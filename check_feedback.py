import numpy as np
from scipy.optimize import brentq

# ---- Point 1: symmetric FOC roots in M2 ----
beta,A,B,alpha = 1.2,1.0,2.5,6.0
def s_sym(p):
    v=np.exp(alpha-beta*p); return v/(1+2*v)
def foc(p):
    s=s_sym(p); return p-(A+B/(2*np.sqrt(s))+1/(beta*(1-s)))
ps=np.linspace(1.5,15,20000); vals=np.array([foc(p) for p in ps])
signs=np.where(np.diff(np.sign(vals)))[0]
print("Point 1: symmetric FOC roots in M2:")
roots=[]
for i in signs:
    r=brentq(foc,ps[i],ps[i+1]); roots.append(r)
    s=s_sym(r)
    # classify: second derivative of profit in s at that share (fixed rival price = r)
    pi2 = -1/(beta*s*(1-s)**2) + B/(4*s**1.5)
    pi_val = s*(r-A)-B*np.sqrt(s)
    print(f"  p={r:.4f}  s={s:.4f}  pi''(s)={pi2:+.3f} ({'local max' if pi2<0 else 'local min'})  profit={pi_val:+.4f}")
print(f"  -> claim 'no symmetric FOC root in [2,10]' was {'FALSE' if len(roots)>0 else 'true'} (brentq needed sign change; bug confirmed)")

# ---- Point 6: exact algebra identity ----
s=np.random.rand(5)*0.98+0.01
lhs=1/(s*(1-s))+1/(1-s)**2; rhs=1/(s*(1-s)**2)
print(f"\nPoint 6: identity max error: {np.abs(lhs-rhs).max():.2e}")
# unique inflection: sqrt(s)=(beta B/4)(1-s)^2
for (b_,B_) in [(1.226,0.22),(1.226,0.25),(1.2,2.5)]:
    g=lambda x: np.sqrt(x)-(b_*B_/4)*(1-x)**2
    sh=brentq(g,1e-12,1-1e-12)
    print(f"  beta={b_}, B={B_}: s_hat={sh:.6f}  sigma=(betaB/4)^2={(b_*B_/4)**2:.6f}  s_hat<=sigma: {sh<=(b_*B_/4)**2}")

# ---- Points 4-5: case U low-share FOC roots & box minima ----
print("\nPoints 4-5: case U")
beta_u=1.226; alpha_u=np.array([1.5,1.2]); A_u=np.array([1.8,2.0]); B_u=np.array([0.22,0.25]); pbar=12.0
# min shares on box: own p=pbar, rivals at 0
for i in range(2):
    others=np.exp(alpha_u[[j for j in range(2) if j!=i]]).sum()
    smin=np.exp(alpha_u[i]-beta_u*pbar)/(1+np.exp(alpha_u[i]-beta_u*pbar)+others)
    print(f"  firm {i}: s_min on box={smin:.2e}  vs sigma={(beta_u*B_u[i]/4)**2:.4e}  -> Thm1 hypothesis {'FAILS' if smin<(beta_u*B_u[i]/4)**2 else 'holds'}")
# low-share FOC roots: firm i FOC given rival at equilibrium price
p_eq=np.array([3.0618,3.4675])
for i in range(2):
    D=1+np.exp(alpha_u[1-i]-beta_u*p_eq[1-i])
    def foc_i(p):
        x=np.exp(alpha_u[i]-beta_u*p); s=x/(D+x)
        return p-(A_u[i]+B_u[i]/(2*np.sqrt(s))+1/(beta_u*(1-s)))
    ps=np.linspace(1.0,pbar,40000); vals=np.array([foc_i(p) for p in ps])
    signs=np.where(np.diff(np.sign(vals)))[0]
    rts=[brentq(foc_i,ps[k],ps[k+1]) for k in signs]
    out=[]
    for r in rts:
        x=np.exp(alpha_u[i]-beta_u*r); s=x/(D+x)
        out.append(f"p={r:.4f},s={s:.6f}")
    print(f"  firm {i} FOC roots (rival at eq): {out}")

# ---- Invariant-box iteration for case U (constructive certificate) ----
print("\nInvariant-box (interval BR-bound) iteration, case U:")
lo=np.array([0.0,0.0]); hi=np.array([pbar,pbar])
def m_i(i,s): return A_u[i]+B_u[i]/(2*np.sqrt(s))+1/(beta_u*(1-s))
for it in range(60):
    lo_n,hi_n=lo.copy(),hi.copy()
    for i in range(2):
        j=1-i
        # share bounds for i on current box:
        smin=np.exp(alpha_u[i]-beta_u*hi[i])/(1+np.exp(alpha_u[i]-beta_u*hi[i])+np.exp(alpha_u[j]-beta_u*lo[j]))
        smax=np.exp(alpha_u[i]-beta_u*lo[i])/(1+np.exp(alpha_u[i]-beta_u*lo[i])+np.exp(alpha_u[j]-beta_u*hi[j]))
        # markup map bounds (m increasing as s decreases? MC dec in s... m = MC(s)+markup(s): MC dec, markup inc; bound crudely:
        cand=[m_i(i,smin),m_i(i,smax)]
        lo_n[i]=max(lo[i],min(cand)*0-0+min(cand)*0+ min(m_i(i,smin),m_i(i,smax)) if False else min(cand))
        hi_n[i]=min(hi[i],max(cand))
    if np.allclose(lo_n,lo) and np.allclose(hi_n,hi): break
    lo,hi=lo_n,hi_n
print(f"  converged box after {it} iters: lo={lo.round(4)} hi={hi.round(4)}")
# check share range and sigma inside converged box
for i in range(2):
    j=1-i
    smin=np.exp(alpha_u[i]-beta_u*hi[i])/(1+np.exp(alpha_u[i]-beta_u*hi[i])+np.exp(alpha_u[j]-beta_u*lo[j]))
    sig=(beta_u*B_u[i]/4)**2
    print(f"  firm {i}: min share in box={smin:.4f} >= sigma={sig:.4f}? {smin>=sig}")
