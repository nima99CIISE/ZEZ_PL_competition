"""Section 5 verification:
(1) exact R-decomposition of d ln(s1/s2)/dR vs finite differences;
(2) engineering vs strategic hub-adoption thresholds."""
import numpy as np
from scipy.optimize import brentq

beta=1.226; alpha=np.array([5.6,5.1])

def solve_eq(A,B,n=2):
    shat=np.array([brentq(lambda s,b=b: np.sqrt(s)-(beta*b/4)*(1-s)**2,1e-14,1-1e-9) for b in B])
    def F(i,x,H):
        s=x/H
        return (alpha[i]-np.log(x))/beta - A[i] - (B[i]/2)*np.sqrt(H/x) - H/(beta*(H-x))
    def root(i,H):
        ss=np.linspace(shat[i]*1.0001,0.995,2500); xs=ss*H
        v=np.array([F(i,x,H) for x in xs]); sg=np.where(np.diff(np.sign(v)))[0]
        if len(sg)==0: return None
        return brentq(lambda x: F(i,x,H), xs[sg[-1]], xs[sg[-1]+1])
    def g(H):
        r=[root(i,H) for i in range(n)]
        if any(x is None for x in r): return None
        return 1+sum(r)-H
    Hbar=1+np.exp(alpha-beta*A-1).sum()
    Hs=np.linspace(1.05,Hbar,120); gv=[g(H) for H in Hs]
    gv=[x if x is not None else np.nan for x in gv]
    sg=np.where(np.diff(np.sign(gv)))[0]
    Hst=brentq(g, Hs[sg[0]], Hs[sg[0]+1])
    x=[root(i,Hst) for i in range(n)]
    s=np.array([x[i]/Hst for i in range(n)])
    p=(alpha-np.log(x))/beta
    return Hst,s,p,np.array(x)

# ---- (1) R-decomposition ----
print("(1) R-decomposition check")
Rbar=5.0
Ao=np.array([1.7,1.9]); Bo=np.array([0.20,0.23])
dA=np.array([0.5,0.7])          # compliance intercept premia (asym)
dB=np.array([-0.03,-0.03])      # density coefficient change (b_E<b_D)
lam=lambda R:(R/Rbar)**2; lamp=lambda R: 2*R/Rbar**2
def AB(R): return Ao+lam(R)*dA, Bo+lam(R)*dB
R0=3.0
A,B=AB(R0); H,s,p,x=solve_eq(A,B)
N=s/(beta*(1-s)**2)-B/(4*np.sqrt(s))
nfac=N/(1/beta+N)
u=lamp(R0)*(dA+dB/(2*np.sqrt(s)))
w=H*s/(1/beta+N)
Phip=(s*N/(1/beta+N)).sum()
dHdR=-(w*u).sum()/(1-Phip)
pred=(u[1]/(1/beta+N[1])-u[0]/(1/beta+N[0])) + (nfac[0]-nfac[1])*dHdR/H
# finite difference
h=1e-4
A1,B1=AB(R0+h); Hh,sh_,ph,xh=solve_eq(A1,B1)
A2,B2=AB(R0-h); Hl,sl,pl,xl=solve_eq(A2,B2)
fd=(np.log(sh_[0]/sh_[1])-np.log(sl[0]/sl[1]))/(2*h)
fdH=(Hh-Hl)/(2*h)
print(f"  equilibrium: s={s.round(4)}, H={H:.4f}")
print(f"  d ln(s1/s2)/dR: formula={pred:.6f}  finite-diff={fd:.6f}  match={abs(pred-fd)<5e-4}")
print(f"  dH/dR: formula={dHdR:.5f}  finite-diff={fdH:.5f}")
print(f"  decomposition: differential-burden term={(u[1]/(1/beta+N[1])-u[0]/(1/beta+N[0])):.6f}, contraction term={(nfac[0]-nfac[1])*dHdR/H:.6f}")
# equal-burden check: dA equal
dAeq=np.array([0.6,0.6]); 
def ABe(R): return Ao+lam(R)*dAeq, Bo+lam(R)*dB
Ae,Be=ABe(R0); He,se,pe,xe=solve_eq(Ae,Be)
Ne=se/(beta*(1-se)**2)-Be/(4*np.sqrt(se)); ne=Ne/(1/beta+Ne)
ue=lamp(R0)*(dAeq+dB/(2*np.sqrt(se)))
we=He*se/(1/beta+Ne); Pe=(se*Ne/(1/beta+Ne)).sum(); dHe=-(we*ue).sum()/(1-Pe)
prede=(ue[1]/(1/beta+Ne[1])-ue[0]/(1/beta+Ne[0]))+(ne[0]-ne[1])*dHe/He
print(f"  equal-intercept-burden case: d ln ratio/dR = {prede:.6f} (sign shows net of sensitivity vs contraction)")

# ---- (2) engineering vs strategic threshold ----
print()
print("(2) hub-adoption thresholds: engineering (AC crossing) vs strategic (profit crossing)")
# carrier 1 may adopt S: (A1,B1) -> (A1s,B1s), fixed cost Kfix; sweep market density scale kappa
# implement density via B_i = Bbase_i/sqrt(dbar): sweep dbar
Bb=np.array([0.60,0.69])   # = b_blend; B_i = Bb/sqrt(dbar)
A_E=np.array([2.2,2.4]); A_S1=2.05; Bb_S1=0.48; Kfix=0.012
def eq_profile(adopt, dbar):
    A=A_E.copy(); Bv=Bb/np.sqrt(dbar)
    if adopt: A=np.array([A_S1,A_E[1]]); Bv=np.array([Bb_S1/np.sqrt(dbar),Bb[1]/np.sqrt(dbar)])
    H,s,p,x=solve_eq(A,Bv)
    prof=s*(p-A)-Bv*np.sqrt(s)
    if adopt: prof[0]-=Kfix
    return s,prof
def eng_gap(dbar):
    # engineering: compare unit costs at carrier 1's PRE-adoption equilibrium share
    s,_=eq_profile(False,dbar)
    s1=s[0]
    cE=A_E[0]+ (Bb[0]/np.sqrt(dbar))/np.sqrt(s1)
    cS=A_S1+ (Bb_S1/np.sqrt(dbar))/np.sqrt(s1) + Kfix/s1
    return cE-cS   # >0 => S cheaper => adopt
def strat_gap(dbar):
    _,pE=eq_profile(False,dbar)
    _,pS=eq_profile(True,dbar)
    return pS[0]-pE[0]  # >0 => adoption raises profit
ds=np.linspace(0.5,12,40)
eg=[eng_gap(d) for d in ds]; sg_=[strat_gap(d) for d in ds]
try:
    i=np.where(np.diff(np.sign(eg)))[0][0]; d_eng=brentq(eng_gap,ds[i],ds[i+1])
except IndexError: d_eng=None
try:
    i=np.where(np.diff(np.sign(sg_)))[0][0]; d_str=brentq(strat_gap,ds[i],ds[i+1])
except IndexError: d_str=None
print(f"  engineering adoption threshold delta_dagger (density units): {d_eng}")
print(f"  strategic adoption threshold delta_A: {d_str}")
if d_eng and d_str:
    print(f"  delta_A > delta_dagger (adoption strategically delayed): {d_str>d_eng}")
# rival response sign at some dbar
dtest=6.0
sE,pE=eq_profile(False,dtest); sS,pS=eq_profile(True,dtest)
print(f"  at dbar={dtest}: rival profit E->S: {pE[1]:.4f} -> {pS[1]:.4f} (falls: {pS[1]<pE[1]}); rival share {sE[1]:.4f}->{sS[1]:.4f}")
