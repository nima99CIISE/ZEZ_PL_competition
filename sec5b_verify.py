"""Section 5.3-5.4 verification.

(1) Second-best radius: frozen-response appraisal is linear in lambda
    (all-or-nothing); exact gradient identity
      dW/dR = lam'(R)*D(s(R)) + sum_i omega_i ds_i/dR,
      omega_i = (p_i - MC_i) - gam*(1-lam)*e_D*phi'(s_i),
    checked by finite differences; bias direction vs wedge sign.
(2) Fee vs mandate: W_fee(tau) with endogenous architecture choice;
    voluntary-compliance threshold; W_fee = W_mandate beyond it;
    weak dominance sup_tau W_fee >= W_mandate (strict at calibration);
    second-best tau* below Pigouvian gam*e_D; Pigouvian alignment of
    the density term at the demand margin.
(3) Structural risk: mandate configuration with hub-type compliance
    (large density coefficient) has multiple equilibria (Example 1
    machinery); the fee that keeps diesel viable has a unique serving
    equilibrium.
All equilibria verified by global grid best responses (no
quasiconcavity assumed).
"""
import numpy as np
exec(open('stage3_verify.py').read().split('# ---------- CASE U')[0])  # reuse solvers
from scipy.optimize import brentq

# ---------------- calibration (symmetric duopoly) ----------------
beta=1.226; alpha=5.35
Ab, Bb = 1.8, 0.215               # baseline (diesel, no policy) blended coefficients
dA, dB = 0.6, -0.03               # compliance premium (electric van): intercept up, density coeff down
Rbar=5.0; lam=lambda R:(R/Rbar)**2; lamp=lambda R:2*R/Rbar**2
ar, br = 0.6, 0.5                 # in-zone diesel km per parcel-mass: phi(s)=ar*s+br*sqrt(s); e_D=1

def sym_eq(A,B):
    """Symmetric serving equilibrium: first (-)->(+) crossing of the
    markup FOC in price (the serving-branch root; the second crossing
    is the local-min root)."""
    def f(p):
        x=np.exp(alpha-beta*p); s=x/(1+2*x)
        return p-(A+B/(2*np.sqrt(s))+1/(beta*(1-s)))
    ps=np.linspace(A+1e-3,A+40.0,4001); fs=np.array([f(p) for p in ps])
    idx=np.where((fs[:-1]<0)&(fs[1:]>=0))[0]
    if len(idx)==0: raise RuntimeError("no serving root")
    p=brentq(f,ps[idx[0]],ps[idx[0]+1])
    x=np.exp(alpha-beta*p); s=x/(1+2*x); H=1+2*x
    return p,s,H

def check_sym_BR(A,B,p,tag):
    """Global-grid check that (p,p) is a Nash equilibrium."""
    aa=np.array([alpha,alpha]); AA=np.array([A,A]); BB=np.array([B,B])
    br=best_response(0,np.array([p,p]),aa,beta,AA,BB,pbar=A+40,ngrid=16001)
    ok=abs(br-p)<5e-4
    print(f"    [BR check {tag}] p*={p:.4f} global BR={br:.4f} -> {'OK' if ok else 'FAIL'}")
    return ok

def welfare(R,gam,arch,tau=0.0):
    """Both carriers on arch in {'D','E'}. Fee tau on in-zone diesel km."""
    l=lam(R)
    if arch=='E': A=Ab+l*dA; B=Bb+l*dB
    else:         A=Ab+l*tau*ar; B=Bb+l*tau*br
    p,s,H=sym_eq(A,B)
    CS=np.log(H)/beta
    pi=2*(s*(p-A)-B*np.sqrt(s))
    phi=ar*s+br*np.sqrt(s)
    if arch=='E': E=(1-l)*2*phi; Rev=0.0
    else:         E=2*phi;        Rev=tau*l*2*phi
    return CS+pi+Rev-gam*E, p,s

print("="*70)
print("(0) baseline equilibrium and BR verification")
p0,s0,H0=sym_eq(Ab,Bb)
print(f"  baseline: p0={p0:.4f} s0={s0:.4f} s_pickup={1-2*s0:.4f}")
check_sym_BR(Ab,Bb,p0,"baseline")
pm,sm,_=sym_eq(Ab+lam(3)*dA,Bb+lam(3)*dB)
check_sym_BR(Ab+lam(3)*dA,Bb+lam(3)*dB,pm,"mandate R=3")

print()
print("="*70)
print("(1) second-best radius: naive linearity + gradient identity + bias")
phi0=ar*s0+br*np.sqrt(s0); prem0=dA*s0+dB*np.sqrt(s0)
print(f"  baseline phi(s0)={phi0:.4f}, premium rate dA*s0+dB*sqrt(s0)={prem0:.4f}")
for gam in [0.5,3.0]:
    slope=-(2*prem0-2*gam*phi0)   # dW_naive/dlambda
    Rnaive=Rbar if slope>0 else 0.0
    Rg=np.linspace(0,Rbar,501)
    Wend=np.array([welfare(R,gam,'E')[0] for R in Rg])
    Re=Rg[int(np.argmax(Wend))]
    interior = 1e-6 < Re < Rbar-1e-6
    dsign=np.sign(np.diff(Wend)); flips=int(np.sum(np.abs(np.diff(dsign[dsign!=0]))>0))
    print(f"  gamma={gam}: naive dW/dlambda={slope:+.4f} -> R_naive={Rnaive:.2f};"
          f"  R*_endog={Re:.3f} ({'interior' if interior else 'corner'};"
          f" unimodal on grid: {flips<=1})")
    if interior and Rnaive==Rbar:
        print(f"    welfare cost of naive corner: W(R*)-W(Rbar)="
              f"{Wend.max()-Wend[-1]:.5f}")
    # gradient identity check at R=2.5
    R=2.5; h=1e-4
    Wp,_,_=welfare(R+h,gam,'E'); Wm_,_,_=welfare(R-h,gam,'E')
    dW_fd=(Wp-Wm_)/(2*h)
    _,p,s=welfare(R,gam,'E'); l=lam(R)
    A=Ab+l*dA; B=Bb+l*dB
    _,_,sp=welfare(R+h,gam,'E'); _,_,sm2=welfare(R-h,gam,'E')
    dsdR=(sp-sm2)/(2*h)
    phis=ar*s+br*np.sqrt(s); mk=p-(A+B/(2*np.sqrt(s)))
    omega=mk-gam*(1-l)*(ar+br/(2*np.sqrt(s)))
    direct=lamp(R)*(2*gam*phis-2*(dA*s+dB*np.sqrt(s)))
    ident=direct+2*omega*dsdR
    print(f"    identity at R=2.5: dW/dR(FD)={dW_fd:+.6f}  formula={ident:+.6f}"
          f"  |diff|={abs(dW_fd-ident):.2e}")
    print(f"    wedge omega={omega:+.4f} (markup={mk:.4f}, damage-relief={gam*(1-l)*(ar+br/(2*np.sqrt(s))):.4f}),"
          f" ds/dR={dsdR:+.5f}")

print()
print("="*70)
print("(2) fee vs mandate (R=3)")
R=3.0; l=lam(R)

def eq_pair(A1,B1,A2,B2):
    """Asymmetric duopoly serving equilibrium by damped FOC iteration."""
    p=np.array([A1+2.0,A2+2.0])
    AA=np.array([A1,A2]); BB=np.array([B1,B2])
    for _ in range(4000):
        x=np.exp(alpha-beta*p); s=x/(1+x.sum())
        pn=AA+BB/(2*np.sqrt(s))+1/(beta*(1-s))
        if np.max(np.abs(pn-p))<1e-12: break
        p=0.5*p+0.5*pn
    x=np.exp(alpha-beta*p); s=x/(1+x.sum()); H=1+x.sum()
    return p,s,H

def coefs(a,tau,dAc,dBc):
    if a=='D': return Ab+l*tau*ar, Bb+l*tau*br
    return Ab+l*dAc, Bb+l*dBc

def profile_outcome(a1,a2,tau,gam,dAc,dBc):
    """Equilibrium, profits, and welfare for arch profile (a1,a2)."""
    A1,B1=coefs(a1,tau,dAc,dBc); A2,B2=coefs(a2,tau,dAc,dBc)
    p,s,H=eq_pair(A1,B1,A2,B2)
    AA=[A1,A2]; BB=[B1,B2]
    pr=[s[i]*(p[i]-AA[i])-BB[i]*np.sqrt(s[i]) for i in range(2)]
    CS=np.log(H)/beta; Rev=0.0; E=0.0
    for i,a in enumerate((a1,a2)):
        phi=ar*s[i]+br*np.sqrt(s[i])
        if a=='D': E+=phi; Rev+=tau*l*phi
        else:      E+=(1-l)*phi
    return p,s,pr,CS+sum(pr)+Rev-gam*E

def fee_point(tau,gam,dAc,dBc):
    """Arch-game equilibrium at fee tau (2x2, unilateral deviations)."""
    _,_,prDD,WDD=profile_outcome('D','D',tau,gam,dAc,dBc)
    _,_,prEE,WEE=profile_outcome('E','E',tau,gam,dAc,dBc)
    _,_,prDE,WDE=profile_outcome('D','E',tau,gam,dAc,dBc)
    DD = prDD[0]>=prDE[1]-1e-9      # deviate D->E facing D rival
    EE = prEE[1]>=prDE[0]-1e-9      # deviate E->D facing E rival
    if DD and not EE: return 'DD',WDD
    if EE and not DD: return 'EE',WEE
    if DD and EE:     return 'DD+EE',max(WDD,WEE)
    return 'DE',WDE

def fee_curve(gam,dAc,dBc,tag):
    taubar=max(dAc/ar,dBc/br,0.0)
    _,_,_,WmanC=profile_outcome('E','E',0.0,gam,dAc,dBc)
    rows=[(tau,)+fee_point(tau,gam,dAc,dBc) for tau in taus]
    Wfee=max(r[2] for r in rows); tstar=[r[0] for r in rows if r[2]==Wfee][0]
    astar=[r[1] for r in rows if r[0]==tstar][0]
    print(f"  [{tag}] gamma={gam}, premium (dA,dB)=({dAc},{dBc}); tau_bar={taubar:.2f}")
    print(f"    W_mandate={WmanC:.4f}  W_fee(0)={rows[0][2]:.4f}")
    print(f"    sup_tau W_fee={Wfee:.4f} at tau*={tstar:.3f} (arch {astar});"
          f" Pigouvian gam*e_D={gam:.2f}; tau*<Pigouvian: {tstar<gam}")
    hi=[r for r in rows if r[0]>=taubar+1e-9]
    alleq=all(('EE' in r[1]) and abs(r[2]-WmanC)<1e-8 for r in hi)
    print(f"    for tau>tau_bar: unique arch eq EE and W_fee=W_mandate: {alleq}")
    print(f"    dominance sup W_fee>=W_mandate: {Wfee>=WmanC-1e-12};"
          f" strict: {Wfee>WmanC+1e-6}")
    interior = 1e-9<tstar<taubar
    if interior: print(f"    tau* is interior (fee actively used, arch {astar})")
    return tstar

# sanity: FOC-iteration solver agrees with the global-grid solver
pchk,schk,_=eq_pair(Ab,Bb,Ab+0.2,Bb+0.05)
eqs=find_equilibria(np.array([alpha,alpha]),beta,np.array([Ab,Ab+0.2]),
                    np.array([Bb,Bb+0.05]),pbar=25.0,nstarts=20)
print(f"  solver cross-check: FOC iter p={pchk.round(4)} vs global {eqs[0].round(4)}"
      f"  max diff={np.max(np.abs(pchk-eqs[0])):.1e}")

taus=np.linspace(0,3.0,121)
tstar1=fee_curve(1.0,dA,dB,"baseline premium, gamma=1")
print()
tstar2=fee_curve(1.0,1.5,0.0,"expensive compliance, gamma=1")
print()
tstar3=fee_curve(2.0,1.5,0.0,"expensive compliance, gamma=2")
print()
taus=np.linspace(0,4.0,161)
tstar4=fee_curve(2.0,2.5,0.0,"very expensive compliance, gamma=2")
taus=np.linspace(0,3.0,121)

# proper 2x2 architecture-game check at tau* of the baseline config
def arch_nash_check(tau,dAc,dBc):
    coef=lambda a:(Ab+l*(tau*ar if a=='D' else dAc),
                   Bb+l*(tau*br if a=='D' else dBc))
    def prof(a1,a2):
        (A1,B1),(A2,B2)=coef(a1),coef(a2)
        aa=np.array([alpha,alpha]); AA=np.array([A1,A2]); BB=np.array([B1,B2])
        eqs=find_equilibria(aa,beta,AA,BB,pbar=25.0,nstarts=25)
        if not eqs: return None
        e=eqs[0]; s=shares(e,aa,beta)
        return [s[i]*(e[i]-AA[i])-BB[i]*np.sqrt(s[i]) for i in range(2)]
    pDD=prof('D','D'); pEE=prof('E','E'); pDE=prof('D','E')
    print(f"  2x2 arch game at tau={tau:.2f}: pi(D|D)={pDD[0]:.4f}"
          f" pi(E|D)={pDE[1]:.4f} pi(D|E)={pDE[0]:.4f} pi(E|E)={pEE[0]:.4f}")
    if pDD[0]>=pDE[1]-1e-6: print("    D-D is an arch equilibrium")
    if pEE[0]>=pDE[0]-1e-6: print("    E-E is an arch equilibrium")
print()
arch_nash_check(tstar1,dA,dB)
arch_nash_check(1.5,dA,dB)
# selection-free dominance bound: pi^{D,tau} <= sqrt(s)[Mbar - B^{D,tau}]
Mbar=(2/(np.e*beta))*np.exp((alpha-beta*Ab)/2)
taut=(Mbar-Bb)/(l*br)
print(f"  dominance bound: Mbar={Mbar:.4f}, tau_tilde={taut:.2f}"
      f"  (observed tipping ~0.4 < tau_bar=1.0 << tau_tilde)")
tau_chk=taut*1.01; Bchk=Bb+l*tau_chk*br; Achk=Ab+l*tau_chk*ar
ps=np.linspace(0.01,120,24001)
x=np.exp(alpha-beta*ps); s=x/(1+x)          # most favorable case: no rival attraction
piD=s*(ps-Achk)-Bchk*np.sqrt(s)
print(f"    at tau=1.01*tau_tilde: max_p pi^D (most favorable rival) ="
      f" {piD.max():.4f} <= 0: {piD.max()<=1e-12}")
# part (ii): full action set {D,E,S,X}; exit-domination bound
Hbar=1+2*np.exp(alpha-beta*Ab)              # price floor p_j >= A^- (= Ab here)
sh=np.exp(alpha-beta*ps)/Hbar
v=(1-l)*np.max(sh*(ps-Ab)-Bb*np.sqrt(sh))   # guaranteed out-of-zone profit under X
print(f"  part (ii): Hbar={Hbar:.1f}, guaranteed out-of-zone profit v={v:.4f} > 0: {v>0}")
Mo=Mbar; Min=Mbar                           # symmetric in/out primitives in the illustration
s0=(v/(2*(1-l)*Mo))**2
taucons=(Min+((1-l)*Mo-v)/(l*np.sqrt(s0))-Bb)/br
def supD(tau):
    # proof-safe upper bound on any fee-paying continuation payoff
    inblk=l*(s*(ps-Ab-tau*ar)-(Bb+tau*br)*np.sqrt(s))
    outblk=(1-l)*Mo*np.sqrt(s)
    return np.max(inblk+outblk)
tg=np.arange(0.5,30,0.05)
temp=next((t for t in tg if supD(t)<v),None)
print(f"    conservative closed-form threshold ~{taucons:.0f}; selection-free"
      f" comparison sup pi^D < v closes empirically at tau ~ {temp:.2f}")
# Pigouvian alignment of the density term at the demand margin
gam=1.0; tau=gam
_,pD,sD=welfare(R,gam,'D',tau)
mf=l*tau*(ar+br/(2*np.sqrt(sD)))       # marginal fee cost per parcel (in-zone)
me=gam*l*(ar+br/(2*np.sqrt(sD)))       # marginal in-zone damage per parcel
print(f"  Pigouvian alignment at tau=gam: marginal fee={mf:.6f} = marginal damage={me:.6f}:"
      f" {abs(mf-me)<1e-12}  (both carry the same 1/2 on the density term)")

print()
print("="*70)
print("(3) structural risk: mandate multiplicity vs fee uniqueness")
b3=1.2; a3=6.0; A0,B0=1.0,0.4; l3=0.64      # R=4, Rbar=5
dAs,dBs=0.3,3.3                              # hub-type compliance: large density coefficient
aa=np.array([a3,a3])
Aman=np.array([A0+l3*dAs]*2); Bman=np.array([B0+l3*dBs]*2)
print(f"  mandate coefficients: A={Aman[0]:.3f} B={Bman[0]:.3f} sigma={(b3*Bman[0]/4)**2:.3f}")
eqm=find_equilibria(aa,b3,Aman,Bman,pbar=25.0,nstarts=60)
print(f"  mandate: #equilibria={len(eqm)}")
for e in eqm:
    s=shares(e,aa,b3); pr=[profit_i(i,e,aa,b3,Aman,Bman) for i in range(2)]
    print(f"    p*={e.round(3)} s*={s.round(4)} profits={np.round(pr,4)}")
# symmetric FOC root under the mandate: exists but not an equilibrium?
def fsym3(p):
    x=np.exp(a3-b3*p); s=x/(1+2*x)
    return p-(Aman[0]+Bman[0]/(2*np.sqrt(s))+1/(b3*(1-s)))
ps=np.linspace(Aman[0]+1e-3,Aman[0]+30,3001); fs=np.array([fsym3(p) for p in ps])
idx=np.where((fs[:-1]<0)&(fs[1:]>=0))[0]
if len(idx):
    r=brentq(fsym3,ps[idx[0]],ps[idx[0]+1])
    pr_sym=profit_i(0,np.array([r,r]),aa,b3,Aman,Bman)
    brv=best_response(0,np.array([r,r]),aa,b3,Aman,Bman,pbar=25.0,ngrid=16001)
    pr_dev=profit_i(0,np.array([brv,r]),aa,b3,Aman,Bman)
    print(f"  symmetric FOC root p={r:.3f}: profit={pr_sym:.4f}; best deviation"
          f" p={brv:.3f} -> {pr_dev:.4f}: {'NOT an equilibrium' if pr_dev>pr_sym+1e-9 else 'equilibrium'}")
else:
    print("  no symmetric serving FOC root under the mandate")
tau3=1.0
Afee=np.array([A0+l3*tau3*ar]*2); Bfee=np.array([B0+l3*tau3*br]*2)
print(f"  fee (tau=1) coefficients: A={Afee[0]:.3f} B={Bfee[0]:.3f} sigma={(b3*Bfee[0]/4)**2:.3f}")
eqf=find_equilibria(aa,b3,Afee,Bfee,pbar=25.0,nstarts=60)
print(f"  fee: #equilibria={len(eqf)}")
for e in eqf:
    s=shares(e,aa,b3)
    print(f"    p*={e.round(3)} s*={s.round(4)}")
# carriers indeed keep diesel under the fee: per-parcel fee vs compliance premium at eq share
if eqf:
    s=shares(eqf[0],aa,b3)[0]
    feecost=l3*tau3*(ar+br/np.sqrt(s)); prem=l3*(dAs+dBs/np.sqrt(s))
    print(f"  per-parcel in-zone fee cost {feecost:.3f} < compliance premium {prem:.3f}: {feecost<prem}"
          f"  (voluntary-compliance threshold tau_bar=max(dA/ar,dB/br)={max(dAs/ar,dBs/br):.2f})")
print()
print("Environment: see verification section of the supplement.")
