import numpy as np
exec(open('stage3_verify.py').read().split('# ---------- CASE U')[0])  # reuse functions

# ---------- CASE U2: realistic home-delivery shares ----------
print("="*70)
print("CASE U2: realistic shares (home delivery ~85%), asymmetric duopoly")
beta=1.226
alpha=np.array([5.6,5.1]); A=np.array([1.8,2.0]); B=np.array([0.22,0.25]); pbar=15.0
eqs=find_equilibria(alpha,beta,A,B,pbar,nstarts=80)
sigma=(beta*B/4)**2
print(f"sigma={sigma}, #eq={len(eqs)}")
for e in eqs:
    s=shares(e,alpha,beta)
    mc=A+B/(2*np.sqrt(s)); mk=1/(beta*(1-s))
    print(f"  p*={e.round(4)} s*={s.round(4)} s0={1-s.sum():.4f} FOCres={np.abs(foc_residual(e,alpha,beta,A,B)).max():.1e}")
    print(f"  MC={mc.round(4)} markup={mk.round(4)}  price order p1<p2:{e[0]<e[1]}  share order s1>s2:{s[0]>s[1]}")
    N = s/(beta*(1-s)**2) - B/(4*np.sqrt(s)); dpsi=s*N/(1/beta+N)
    print(f"  Phi'={dpsi.sum():.5f} < sum s={s.sum():.5f}: {dpsi.sum()<s.sum()}")

# ---------- CASE M2: bistability / tipping ----------
print("\n"+"="*70)
print("CASE M2: strong density economies, alpha high -> asymmetric equilibria")
beta2=1.2; alpha2=np.array([6.0,6.0]); A2=np.array([1.0,1.0]); B2=np.array([2.5,2.5]); pbar2=25.0
sig2=(beta2*B2/4)**2
eqs2=find_equilibria(alpha2,beta2,A2,B2,pbar2,nstarts=100)
print(f"sigma={sig2}, #eq found={len(eqs2)}")
for e in eqs2:
    s=shares(e,alpha2,beta2)
    pr=[profit_i(i,e,alpha2,beta2,A2,B2) for i in range(2)]
    print(f"  p*={e.round(4)} s*={s.round(4)} profits={np.round(pr,5)}")
    # verify global BR for both
    for i in range(2):
        br=best_response(i,e,alpha2,beta2,A2,B2,pbar2,ngrid=16001)
        print(f"    firm {i}: BR={br:.4f} vs p={e[i]:.4f}  diff={abs(br-e[i]):.2e}")
# symmetric FOC root (not an equilibrium?): solve p=m(s(p)) symmetric
from scipy.optimize import brentq
def symroot(p):
    v=np.exp(alpha2[0]-beta2*p); s=v/(1+2*v)
    return p-(A2[0]+B2[0]/(2*np.sqrt(s))+1/(beta2*(1-s)))
try:
    r=brentq(symroot,2,10)
    v=np.exp(alpha2[0]-beta2*r); s=v/(1+2*v)
    pi_sym=s*(r-A2[0])-B2[0]*np.sqrt(s)
    # deviation payoff: best response to rival at r
    p_test=np.array([r,r]); brv=best_response(0,p_test,alpha2,beta2,A2,B2,pbar2,ngrid=16001)
    q=np.array([brv,r]); pi_dev=profit_i(0,q,alpha2,beta2,A2,B2)
    print(f"  symmetric FOC root p={r:.4f}, s={s:.4f}, profit={pi_sym:.4f}; best deviation p={brv:.3f} gives {pi_dev:.5f} -> {'NOT an equilibrium' if pi_dev>pi_sym+1e-9 else 'equilibrium'}")
except ValueError:
    print("  no symmetric FOC root in [2,10]")

# ---------- CASE T: triopoly under condition ----------
print("\n"+"="*70)
print("CASE T: triopoly, condition satisfied")
alpha3=np.array([5.6,5.1,4.7]); A3=np.array([1.8,2.0,2.1]); B3=np.array([0.22,0.25,0.28]); 
eqs3=find_equilibria(alpha3,1.226,A3,B3,15.0,nstarts=60)
print(f"#eq={len(eqs3)}")
for e in eqs3:
    s=shares(e,alpha3,1.226,)
    print(f"  p*={e.round(4)} s*={s.round(4)} s0={1-s.sum():.4f} FOCres={np.abs(foc_residual(e,alpha3,1.226,A3,B3)).max():.1e}")

# ---------- data for bistability figure ----------
print("\nFigure data: profit of firm 1 vs p1, rival serving (p2=4.05) vs rival corner (p2=25)")
ps=np.linspace(1.0,12,23)
for tag,p2 in [("serve",None),("corner",25.0)]:
    if tag=="serve":
        # use the serving price from the asymmetric equilibrium found
        p2v=[e for e in eqs2 if abs(e[0]-25)>1 or abs(e[1]-25)>1]
        p2 = p2v[0][np.argmax(np.abs(p2v[0]-25)<1e-3)] if p2v else 4.05
        # firm2 serving price = the non-corner component
        e=p2v[0] if p2v else None
        p2 = e[1] if e is not None and e[1]<20 else (e[0] if e is not None else 4.05)
    row=[f"({p:.2f},{profit_i(0,np.array([p,p2]),alpha2,beta2,A2,B2):.4f})" for p in ps]
    print(f"  p2={p2:.3f} [{tag}]: "+" ".join(row))
