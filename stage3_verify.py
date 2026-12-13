"""
Stage-3 pricing game: numerical verification of Lemma/Theorem claims.
Model: n carriers + outside option. s_i = exp(a_i - b*p_i)/(1+sum_j exp(...)).
Profit_i = s_i*p_i - A_i*s_i - B_i*sqrt(s_i)   (Lambda=1, K dropped: fixed).
Claims tested:
 (1) FOC  p = A + B/(2 sqrt(s)) + 1/(b(1-s)) at interior optimum.
 (2) sigma_i=(b*B_i/4)^2 concavity threshold: pi concave in s iff s>=~sigma.
 (3) Uniqueness when all FOC roots have s>sigma (aggregative bound Phi'<sum s).
 (4) Multiplicity constructible when condition fails.
Global best responses computed by dense grid + refinement (no quasiconcavity assumed).
"""
import numpy as np

rng = np.random.default_rng(7)

def shares(p, alpha, beta):
    v = np.exp(alpha - beta*p)
    return v/(1.0+v.sum())

def profit_i(i, p, alpha, beta, A, B):
    s = shares(p, alpha, beta)
    return s[i]*p[i] - A[i]*s[i] - B[i]*np.sqrt(max(s[i],1e-300))

def best_response(i, p, alpha, beta, A, B, pbar, ngrid=4001):
    grid = np.linspace(1e-6, pbar, ngrid)
    vals = np.empty(ngrid)
    q = p.copy()
    for k,pi in enumerate(grid):
        q[i]=pi; vals[k]=profit_i(i,q,alpha,beta,A,B)
    k0 = int(np.argmax(vals))
    lo, hi = grid[max(k0-1,0)], grid[min(k0+1,ngrid-1)]
    # golden refine
    gr=(np.sqrt(5)-1)/2
    a_,b_=lo,hi
    c=b_-gr*(b_-a_); d=a_+gr*(b_-a_)
    for _ in range(80):
        q[i]=c; fc=profit_i(i,q,alpha,beta,A,B)
        q[i]=d; fd=profit_i(i,q,alpha,beta,A,B)
        if fc>fd: b_=d
        else: a_=c
        c=b_-gr*(b_-a_); d=a_+gr*(b_-a_)
    return 0.5*(a_+b_)

def find_equilibria(alpha,beta,A,B,pbar,nstarts=120,tol=1e-7):
    eqs=[]
    n=len(alpha)
    for _ in range(nstarts):
        p = rng.uniform(0,pbar,n)
        for it in range(600):
            pn = p.copy()
            for i in range(n):
                pn[i]=best_response(i,pn,alpha,beta,A,B,pbar,ngrid=1201)
            if np.max(np.abs(pn-p))<tol: p=pn; break
            p=pn
        # polish with fine grid BR check
        ok=True
        for i in range(n):
            br=best_response(i,p,alpha,beta,A,B,pbar,ngrid=8001)
            if abs(br-p[i])>5e-4: ok=False; break
            p[i]=br
        if ok:
            if not any(np.max(np.abs(p-e))<1e-3 for e in eqs):
                eqs.append(p.copy())
    return eqs

def foc_residual(p,alpha,beta,A,B):
    s=shares(p,alpha,beta)
    return p - (A + B/(2*np.sqrt(s)) + 1/(beta*(1-s)))

# ---------- CASE U: calibrated-style, condition satisfied ----------
print("="*70)
print("CASE U: Dutch-calibrated style duopoly (condition sigma satisfied)")
beta=1.226
alpha=np.array([1.5,1.2])       # ASCs vs pickup
A=np.array([1.8,2.0])           # blended density-independent unit cost (EUR)
B=np.array([0.22,0.25])         # blended density coefficient / sqrt(deltabar)
pbar=12.0
sigma=(beta*B/4)**2
eqs=find_equilibria(alpha,beta,A,B,pbar)
print(f"sigma thresholds: {sigma}")
print(f"number of distinct equilibria found from 120 starts: {len(eqs)}")
for e in eqs:
    s=shares(e,alpha,beta)
    print(f"  p*={e.round(4)}  s*={s.round(4)}  s0={1-s.sum():.4f}")
    print(f"  FOC residual: {foc_residual(e,alpha,beta,A,B)}")
    print(f"  s vs sigma:  {s} >= {sigma} ? {np.all(s>=sigma)}")
    # markup decomposition
    mc=A+B/(2*np.sqrt(s)); mk=1/(beta*(1-s))
    print(f"  MC={mc.round(4)}  markup={mk.round(4)}  MC+mk={ (mc+mk).round(4)}")

# aggregative bound check along H
def phi_prime_bound_check(alpha,beta,A,B,eq):
    s=shares(eq,alpha,beta)
    N = s/(beta*(1-s)**2) - B/(4*np.sqrt(s))
    dpsi = s*N/(1/beta + N)
    print(f"  dpsi/dH per firm: {dpsi.round(5)}  vs s_i: {s.round(5)}  -> Phi'={dpsi.sum():.5f} < sum s={s.sum():.5f}: {dpsi.sum()<s.sum()}")
for e in eqs: phi_prime_bound_check(alpha,beta,A,B,e)

# concavity threshold check (claim 2): numerically find where pi''(s)=0 vs sigma
print("\nConcavity threshold vs sigma (sufficient, conservative):")
for i,(Bi,) in enumerate(zip(B)):
    f=lambda s: -(1/beta)*(1/(s*(1-s))+1/(1-s)**2)+Bi/(4*s**1.5)
    # find sign change
    ss=np.logspace(-7,-0.3,4000)
    vals=np.array([f(x) for x in ss])
    idx=np.where(np.diff(np.sign(vals)))[0]
    exact = ss[idx[0]] if len(idx) else np.nan
    print(f"  firm {i}: exact pi''=0 at s={exact:.2e}; sigma (sufficient)={sigma[i]:.2e}; sigma>=exact: {sigma[i]>=exact}")

# ---------- CASE M: strong density economies -> multiplicity ----------
print("\n"+"="*70)
print("CASE M: scan B to find multiplicity (symmetric duopoly)")
beta2=1.2; alpha2=np.array([2.0,2.0]); A2=np.array([1.0,1.0]); pbar2=25.0
for Bval in [1.5,2.0,2.5,3.0,3.5,4.0]:
    B2=np.array([Bval,Bval])
    eqs2=find_equilibria(alpha2,beta2,A2,B2,pbar2,nstarts=60)
    sig2=(beta2*Bval/4)**2
    desc=[]
    for e in eqs2:
        s=shares(e,alpha2,beta2)
        desc.append(f"p={e.round(3)} s={s.round(3)}")
    print(f"  B={Bval}: sigma={sig2:.3f}  #eq={len(eqs2)}  {desc}")
