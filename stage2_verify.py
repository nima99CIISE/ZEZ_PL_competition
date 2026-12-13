"""Stage-2 verification: (1) tipping with exit in the full split-logit
model (no price cap involvement); (2) comparative-statics signs."""
import numpy as np
rng = np.random.default_rng(11)

def shares_split(p, alpha, beta, active_in):
    """returns (s_in, s_out): in-zone choice set = active carriers only."""
    x = np.exp(alpha - beta*p)
    s_out = x/(1+x.sum())
    xin = x*active_in
    s_in = xin/(1+xin.sum())
    return s_in, s_out

def profit_i(i, p, theta, par):
    """theta[i] in {'E','X'}; par dict with lam, alpha, beta, Ain,Bin, Ao,Bo"""
    lam,al,be = par['lam'],par['alpha'],par['beta']
    active = np.array([1.0 if t=='E' else 0.0 for t in theta])
    s_in, s_out = shares_split(p, al, be, active)
    si, so = s_in[i], s_out[i]
    prof = (1-lam)*( so*p[i] - par['Ao'][i]*so - par['Bo'][i]*np.sqrt(max(so,1e-300)) )
    if theta[i]=='E':
        prof += lam*( si*p[i] - par['Ain'][i]*si - par['Bin'][i]*np.sqrt(max(si,1e-300)) )
    return prof

def best_response(i,p,theta,par,pbar,ngrid=3001):
    grid=np.linspace(1e-6,pbar,ngrid); q=p.copy(); best=-1e18; arg=grid[0]
    for pi in grid:
        q[i]=pi; v=profit_i(i,q,theta,par)
        if v>best: best,arg=v,pi
    # refine
    lo,hi=max(arg-(pbar/ngrid),1e-6),arg+(pbar/ngrid)
    gr=(np.sqrt(5)-1)/2; a_,b_=lo,hi
    for _ in range(70):
        c=b_-gr*(b_-a_); d=a_+gr*(b_-a_)
        q[i]=c; fc=profit_i(i,q,theta,par); q[i]=d; fd=profit_i(i,q,theta,par)
        if fc>fd: b_=d
        else: a_=c
    return 0.5*(a_+b_)

def stage3_eq(theta,par,pbar,nstarts=25):
    n=len(theta); eqs=[]
    for _ in range(nstarts):
        p=rng.uniform(1,pbar,n)
        for it in range(400):
            pn=p.copy()
            for i in range(n): pn[i]=best_response(i,pn,theta,par,pbar)
            if np.max(np.abs(pn-p))<1e-6: p=pn; break
            p=pn
        if not any(np.max(np.abs(p-e))<1e-3 for e in eqs): eqs.append(p.copy())
    # return profits at first equilibrium 
    return eqs

par = dict(lam=0.6, alpha=np.array([6.0,6.0]), beta=1.2,
           Ain=np.array([1.0,1.0]), Bin=np.array([2.5,2.5]),
           Ao=np.array([1.0,1.0]), Bo=np.array([0.4,0.4]))
pbar=25.0

print("="*70)
print("TIPPING CHECK: continuation-profit matrix of the stage-2 subgame {E,X}")
profiles=[('E','E'),('E','X'),('X','E'),('X','X')]
Pi={}
for th in profiles:
    eqs=stage3_eq(list(th),par,pbar)
    e=eqs[0]
    prof=[profit_i(i,e,list(th),par) for i in range(2)]
    Pi[th]=(np.array(prof),e,len(eqs))
    print(f"  theta={th}: #stage3-eq={len(eqs)}  p*={e.round(3)}  Pi={np.round(prof,4)}")
# anti-coordination inequalities
c1 = Pi[('E','X')][0][0] > Pi[('X','X')][0][0]   # serve alone beats exit given rival exits
c2 = Pi[('X','E')][0][0] > Pi[('E','E')][0][0]   # exit beats serve given rival serves
c3 = Pi[('X','E')][0][1] > Pi[('X','X')][0][1]
c4 = Pi[('E','X')][0][1] > Pi[('E','E')][0][1]
print(f"  hawk-dove pattern: serve-alone-profitable={c1 and c3}, serve-together-dominated={c2 and c4}")
print(f"  => pure stage-2 equilibria: (E,X) and (X,E): {c1 and c2 and c3 and c4}")

print()
print("="*70)
print("COMPARATIVE-STATICS SIGNS (serving branch, case U2-style)")
par2 = dict(lam=0.6, alpha=np.array([5.6,5.1]), beta=1.226,
            Ain=np.array([1.9,2.1]), Bin=np.array([0.25,0.28]),
            Ao=np.array([1.7,1.9]), Bo=np.array([0.20,0.23]))
def eq_shares(par2):
    eqs=stage3_eq(['E','E'],par2,15.0,nstarts=8)
    e=eqs[0]
    active=np.array([1.0,1.0])
    s_in,s_out=shares_split(e,par2['alpha'],par2['beta'],active)
    return e,s_in,(len(eqs))
e0,s0,ne=eq_shares(par2)
print(f"  baseline: #eq={ne} p={e0.round(4)} s_in={s0.round(4)} s0_in={1-s0.sum():.4f}")
# shift carrier 2's in-zone intercept up (compliance cost shock to the smaller carrier)
import copy
par3=copy.deepcopy(par2); par3['Ain']=par3['Ain']+np.array([0.0,0.3])
e1,s1,ne1=eq_shares(par3)
print(f"  after dA2=+0.3: #eq={ne1} p={e1.round(4)} s_in={s1.round(4)} s0_in={1-s1.sum():.4f}")
print(f"  signs: ds1={s1[0]-s0[0]:+.4f} (predict +), ds2={s1[1]-s0[1]:+.4f} (predict -), ds_pickup={(1-s1.sum())-(1-s0.sum()):+.4f} (predict +)")
hhi0=(s0**2).sum()/(s0.sum()**2); hhi1=(s1**2).sum()/(s1.sum()**2)
print(f"  carrier HHI (within home delivery): {hhi0:.4f} -> {hhi1:.4f}  (concentration {'rises' if hhi1>hhi0 else 'falls'})")
# also B-shift
par4=copy.deepcopy(par2); par4['Bin']=par4['Bin']+np.array([0.0,0.15])
e2,s2,_=eq_shares(par4)
print(f"  after dB2=+0.15: ds1={s2[0]-s0[0]:+.4f} (+), ds2={s2[1]-s0[1]:+.4f} (-)")
