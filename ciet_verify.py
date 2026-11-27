"""Independent numerical audit of the *normal*, flat-DOS symmetric ECIT kernel.
Not a general CIET crossover, experimental validation, or new production solver.
Energy eV, potential V, temperature K, positive anodic. Normalized Gaussian kernel.
References: Bazant 2023 doi:10.1039/D3FD00108C Eqs. 66–72, 158–162;
Zhang et al. ChemRxiv v2 (2024) Eqs. 3–9, doi:10.26434/chemrxiv-2024-d00cp-v2.
"""
import argparse, json, platform
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.integrate import quad
from scipy.special import expit, erfc
from scipy.optimize import least_squares
import ciet
KB=ciet.KB; TREF=ciet.TREF

@lru_cache(maxsize=8192)
def kernel(L, f, derivative=False):
    """Normalized oxidation integral K(f,L); derivative w.r.t. dimensionless f."""
    L=float(L);f=float(f)
    if not np.isfinite([L,f]).all() or not (0.5<=L<=120 and abs(f)<=70):
        raise ValueError('Audit domain: 0.5<=lambda/kBT<=120, |formal eta/kBT|<=70')
    def integrand(y):
        z=f-L-2*np.sqrt(L)*y
        p=expit(z)
        return np.exp(-y*y)/np.sqrt(np.pi)*p*(expit(-z) if derivative else 1.)
    v,e=quad(integrand,-14,14,epsabs=1e-28,epsrel=2e-10,limit=160)
    if v<=0 or e>max(1e-27,1e-7*v):raise ArithmeticError('Quadrature accuracy screen failed')
    return v

def kernel_energy(L,f):
    """Independent integration in electron energy x=(epsilon-E_F)/kBT."""
    center=L-f; width=28*np.sqrt(L)
    def integrand(x):
        return np.exp(-(x-center)**2/(4*L))/np.sqrt(4*np.pi*L)*expit(-x)
    lo,hi=center-width,center+width
    pts=sorted(set([lo,hi]+[x for x in [0.,center] if lo<x<hi]))
    return sum(quad(integrand,a,b,epsabs=1e-28,epsrel=2e-10,limit=160)[0] for a,b in zip(pts[:-1],pts[1:]))

def approx_kernel(L,f):
    return .5*erfc((L-np.sqrt(1+np.sqrt(L)+f*f))/(2*np.sqrt(L)))*expit(f)

def exact_rates(T,eta,theta,activity,lam,w,barrier,scale):
    if not np.isfinite([T,eta,theta,activity,lam,w,barrier,scale]).all() or not (220<=T<=430 and 0<theta<1 and activity>0 and lam>0 and scale>0 and barrier>=0):raise ValueError('Invalid exact-rate input')
    t=KB*T; z=eta/t; c=expit(np.log(activity)-w/t); f=z+np.log(c/theta); L=lam/t
    amp=scale*np.exp(-barrier*(1/t-1/(KB*TREF)))*(1-theta)
    # Evaluate both directions independently; stable net uses larger partial rate.
    ox=amp*theta*kernel(L,f); red=amp*c*kernel(L,-f)
    net=ox*(-np.expm1(-z)) if z>=0 else red*np.expm1(z)
    G=amp*(theta*kernel(L,f,True)+c*kernel(L,-f,True))/t
    return ox,red,net,G,c,f

def ref_scale(j0,T_C=25,theta=.5,activity=1.,lam=.14,w=0.,barrier=.05,model='ECIT',alpha=.5):
    """Map measured volumetric j0 at fixed reference state to existing solver reference mode.
    j0 in mA/cm3; returned scale in A/cm3. Do not re-normalize at every target T.
    """
    if not np.isfinite([j0,T_C,theta,activity,lam,w,barrier,alpha]).all() or not (j0>0 and 220<=T_C+273.15<=430 and 0<theta<1 and activity>0 and .03<=lam<=2 and -.3<=w<=.3 and 0<=barrier<=1 and .1<=alpha<=.9 and model in ('ECIT','ICET')):raise ValueError('Invalid normalization input')
    i0=float(ciet.rates(T_C+273.15,0,theta,activity,lam,w,barrier,1,model,alpha)[0]); scale=j0*.001/i0
    if not 1e-8<=scale<=1e5:raise ValueError('Reference scale outside existing solver bounds; do not silently clip')
    return dict(model=model,scale_mode='reference',scale_Acm3=scale,j0_mAcm3=j0,lambda_eV=lam,w_ads_eV=w,barrier_eV=barrier,alpha=alpha,a_Li=activity)

def curve(T_C=25,theta=.5,activity=1.,lam=.14,w=0.,barrier=.05,scale=.02,limit_mV=150):
    if not (1<=limit_mV<=500):raise ValueError('Limit: 1–500 mV')
    T=T_C+273.15; rows=[]
    for eta in np.linspace(-limit_mV,limit_mV,101)/1000:
        ox,red,I,G,c,f=exact_rates(T,eta,theta,activity,lam,w,barrier,scale)
        ao,ar,ai,_,_=map(float,ciet.rates(T,eta,theta,activity,lam,w,barrier,scale))
        rows.append(dict(eta_mV=eta*1000,formal_eta_mV=f*KB*T*1000,exact_I_A=I,approx_I_A=ai,exact_G_S=G,exact_ox_A=ox,exact_red_A=red,approx_ox_A=ao,approx_red_A=ar,partial_rel_error_pct=100*max(abs(ao/ox-1),abs(ar/red-1)),normal_screen=abs(f)*KB*T<lam,strict_eta_screen=abs(f)*KB*T<.1*lam,barrier_ratio=barrier/lam,thermal_ratio=KB*T/lam))
    return pd.DataFrame(rows)

def normalization(j0=100,theta=.5,activity=1.,lam=.14,w=0.,barrier=.05,model='ECIT',alpha=.5):
    patch=ref_scale(j0,25,theta,activity,lam,w,barrier,model,alpha); rows=[]
    for T_C in [-40,-20,-10,0,10,25,35,45,60,80]:
        T=T_C+273.15;t=KB*T
        ref=patch['scale_Acm3']; matched=j0*.001/float(ciet.rates(T,0,theta,activity,lam,w,barrier,1,model,alpha)[0])
        row=dict(T_C=T_C,ref_j0_mAcm3=float(ciet.rates(T,0,theta,activity,lam,w,barrier,ref,model,alpha)[0])*1000,matched_j0_mAcm3=float(ciet.rates(T,0,theta,activity,lam,w,barrier,matched,model,alpha)[0])*1000,reference_scale_Acm3=ref,matched_scale_Acm3=matched,barrier_factor=np.exp(-barrier*(1/t-1/(KB*TREF))))
        for name,s in [('reference',ref),('matched',matched)]:row[name+'_j_50mV_mAcm3']=1000*float(ciet.rates(T,.05,theta,activity,lam,w,barrier,s,model,alpha)[2])
        rows.append(row)
    return patch,pd.DataFrame(rows)

def audit():
    rows=[]
    for T in [233.15,273.15,298.15,318.15,353.15]:
      for lam in [.03,.06,.12,.14,.25,.6,1.,2.]:
        L=lam/(KB*T)
        for f in [-20,-10,-6,-3,-1,0,1,3,6,10,20]:
          ex=kernel(L,f); ap=approx_kernel(L,f); rows.append(dict(T_C=T-273.15,lambda_eV=lam,lambda_over_kBT=L,formal_eta_over_kBT=f,formal_eta_over_lambda=abs(f)/L,exact_K=ex,approx_K=ap,error_pct=100*(ap/ex-1),abs_error_pct=100*abs(ap/ex-1),detail_balance_log_error=abs(np.log(ex)-np.log(kernel(L,-f))-f),normal_eta_screen=abs(f)<L,strict_eta_screen=abs(f)<.1*L))
    d=pd.DataFrame(rows); checks=[]; sweep=[]
    for T in [253.15,298.15,318.15]:
      for lam in [.12,.25,.6]:
       for x,a,w in [(.2,.5,.03),(.5,1,0),(.8,1.5,-.03)]:
        for eta in [-.1,-.03,0,.03,.1]:
         args=(T,eta,x,a,lam,w,.03,.02);o,r,i,G,c,f=exact_rates(*args);ao,ar,ai,_,_=map(float,ciet.rates(*args)); z=eta/(KB*T)
         h=1e-6;ip=exact_rates(T,eta+h,*args[2:])[2];im=exact_rates(T,eta-h,*args[2:])[2];fd=(ip-im)/(2*h)
         sweep.append(dict(T_C=T-273.15,lambda_eV=lam,theta=x,a_Li=a,w_eV=w,eta_mV=eta*1000,exact_I_A=i,approx_I_A=ai,relative_current_error_pct=100*abs(ai/i-1) if eta else np.nan,partial_error_pct=100*max(abs(ao/o-1),abs(ar/r-1)),balance_log_error=abs(np.log(o/r)-z),approx_balance_log_error=abs(np.log(ao/ar)-z),net_identity_error=abs(i-(o-r))/max(o,r),differential_relative_error=abs(fd-G)/max(abs(G),1e-30),equilibrium_slope_error=abs(G-o/(KB*T))/G if not eta else np.nan,normal_eta_screen=abs(f)*KB*T<lam))
    s=pd.DataFrame(sweep)
    def check(name,v,tol):checks.append(dict(check=name,value=float(v),limit=tol,status='pass' if v<=tol else 'fail'))
    check('Independent electron-energy quadrature',max(abs(kernel_energy(L,f)/kernel(L,f)-1) for L in [1.,5.,10.,30.,60.,100.] for f in [-20.,-3.,0.,3.,20.]),1e-8)
    check('Independent MHC directional detailed balance (log)',d.detail_balance_log_error.max(),1e-8)
    check('Exact ECIT detailed balance (log)',s.balance_log_error.max(),1e-8)
    check('Existing ECIT detailed balance (log)',s.approx_balance_log_error.max(),1e-8)
    check('Stable net vs independent partial difference',s.net_identity_error.max(),1e-8)
    check('Exact differential conductance vs finite difference',s.differential_relative_error.max(),1e-6)
    check('Exact equilibrium G = I0/kBT',s.equilibrium_slope_error.max(),1e-8)
    check('Exact equilibrium net current',s.loc[s.eta_mV==0,'exact_I_A'].abs().max(),1e-14)
    check('Existing equilibrium net current',s.loc[s.eta_mV==0,'approx_I_A'].abs().max(),1e-14)
    # Common thermal factor must not change detailed balance; recover its analytic log slope.
    B=.08;T=253.15; r1=ciet.rates(T,.03,.5,1,.25,0,B,1)[0];r0=ciet.rates(T,.03,.5,1,.25,0,0,1)[0]
    check('Thermal barrier factor log ratio',abs(np.log(r1/r0)+B*(1/(KB*T)-1/(KB*TREF))),1e-12)
    # ICET limiting BV law: independent detailed balance and equilibrium slope.
    ic_err=[];ic_slope=[]
    for T in [253.15,298.15,318.15]:
      for alpha in [.2,.5,.8]:
        for eta in [-.1,0,.1]:
          o,r,i,*_=ciet.rates(T,eta,.7,.5,.14,.03,.08,.02,'ICET',alpha)
          ic_err.append(abs(np.log(o/r)-eta/(KB*T)))
          if eta==0:
            h=1e-7;g=(ciet.rates(T,h,.7,.5,.14,.03,.08,.02,'ICET',alpha)[2]-ciet.rates(T,-h,.7,.5,.14,.03,.08,.02,'ICET',alpha)[2])/(2*h)
            ic_slope.append(abs(g/(o/(KB*T))-1))
    check('ICET detailed balance (log)',max(ic_err),1e-8)
    check('ICET equilibrium differential slope',max(ic_slope),1e-8)
    _,n=normalization();check('Matched j0 invariance (mA/cm3)',abs(n.matched_j0_mAcm3-100).max(),1e-10)
    check('Reference j0 anchor at 25 C',abs(n.loc[n.T_C==25,'ref_j0_mAcm3'].iloc[0]-100),1e-10)
    return d,s,pd.DataFrame(checks),n

def fit_bias_demo():
    # No noise: solely assess approximation-induced parameter bias. Fixed measured coverage/adsorption and B.
    # Three temperatures, theta/a varied. Fit lambda + scale only; not a real identifiability test.
    rows=[]
    for lam in [.12,.25,.6]:
        for T in [273.15,298.15,318.15]:
          for th,a in [(.3,.5),(.5,1.),(.75,1.5)]:
            for eta in [-.06,-.03,.03,.06]:
                rows.append((lam,T,th,a,eta,exact_rates(T,eta,th,a,lam,0,.03,.02)[2]))
    df=pd.DataFrame(rows,columns=['true_lambda','T','theta','a','eta','I_exact']); out=[]
    for lam,d in df.groupby('true_lambda'):
        T,th,a,e,y=[d[k].to_numpy() for k in ['T','theta','a','eta','I_exact']]; sig=np.max(abs(y));
        def residual(p):return (ciet.rates(T,e,th,a,p[0],0,.03,np.exp(p[1]))[2]-y)/sig
        res=least_squares(residual,[.2,np.log(.02)],bounds=([.03,-20],[2,5]),xtol=1e-12,ftol=1e-12,gtol=1e-12)
        out.append(dict(true_lambda_eV=lam,fit_lambda_eV=res.x[0],lambda_bias_meV=1000*(res.x[0]-lam),true_scale_A=.02,fit_scale_A=np.exp(res.x[1]),relative_RMSE_to_peak_pct=100*np.sqrt(np.mean(res.fun**2)),success=res.success))
    return pd.DataFrame(out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/ciet_verification');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    d,s,c,n=audit(); b=fit_bias_demo()
    for name,v in [('kernel_grid',d),('state_grid',s),('checks',c),('normalization',n),('synthetic_fit_bias',b)]:v.to_csv(out/(name+'.csv'),index=False)
    meta=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,kernel_count=len(d),state_count=len(s),max_kernel_error_pct=float(d.abs_error_pct.max()),max_normal_eta_screen_error_pct=float(d.loc[d.normal_eta_screen,'abs_error_pct'].max()),max_strict_eta_screen_error_pct=float(d.loc[d.strict_eta_screen,'abs_error_pct'].max()),max_state_partial_error_pct=float(s.partial_error_pct.max()),max_absolute_kernel_error=float((d.approx_K-d.exact_K).abs().max()),checks_pass=bool((c.status=='pass').all()),scope='Normalized flat-DOS symmetric normal ECIT kernel only; eta screens do not certify physical regime.')
    (out/'summary.json').write_text(json.dumps(meta,indent=2));print(c.to_string(index=False));print(json.dumps(meta,indent=2));print(b.to_string(index=False));return 0 if meta['checks_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
