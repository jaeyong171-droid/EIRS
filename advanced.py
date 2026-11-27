"""Global flat-DOS MHC comparison. Exploratory, not full CIET."""
import io
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit, roots_legendre
from mhc_ciet_starter import KB
import core
from matplotlib import pyplot as plt

# Gaussian integral over +/- 12; 768 nodes, tested against adaptive quadrature.
x,w=roots_legendre(768); x=x*12; w=w*12*np.exp(-x*x)/np.sqrt(np.pi)
def kernel(T,eta,lam,derivative=False):
    t=np.asarray(T)*KB; lam=np.broadcast_to(lam,t.shape)
    a=(lam[:,None]-eta[:,None]+np.sqrt(4*lam*t)[:,None]*x)/t[:,None]
    f=expit(-a)
    return (f*expit(a)/t[:,None] if derivative else f)@w

MODELS={'H0':(False,False),'H1':(False,True),'H2':(True,False),'H3':(True,True)}
def global_fit(req):
    d=pd.read_csv(io.StringIO(req['text'].lstrip('\ufeff'))); kind=req.get('kind','current')
    if kind not in ('current','resistance'):raise ValueError('Unknown data type')
    if 'group' not in d or d.group.isna().any():raise ValueError('group column required')
    group=d.group.astype(str).str.strip(); names=sorted(group.unique()); ng=len(names); gi=pd.Categorical(group,categories=names).codes
    T=d.T_C.to_numpy(float)+273.15; e=d.eta_mV.to_numpy(float)/1000; y=d['I_A' if kind=='current' else 'Rct_ohm'].to_numpy(float)
    if not 2<=ng<=12 or len(y)>3000 or min(group.value_counts())<4:raise ValueError('2–12 groups, >=4 rows/group, <=3000 rows required')
    if not np.isfinite(np.r_[T,e,y]).all() or np.any((T<220)|(T>430)) or np.any(abs(e)>.5):raise ValueError('Supported T: 220–430 K; |eta| <= 500 mV; finite data required')
    if kind=='resistance' and np.any(y<=0):raise ValueError('Positive resistance required')
    if kind=='current' and np.max(abs(y))==0:raise ValueError('Nonzero currents required')
    if req.get('symmetric'):
        if kind!='resistance' or np.any(abs(e)>1e-12):raise ValueError('R/2 only for equilibrium identical symmetric cells')
        y=y/2
    # Optional known standard deviations on fitting scale (A or ln R).
    sig=d.sigma.to_numpy(float) if 'sigma' in d else np.full(len(y),max(abs(y)) if kind=='current' else 1.)
    if not np.isfinite(sig).all() or np.any(sig<=0):raise ValueError('sigma must be positive (A for current, log-R for resistance)')
    if req.get('symmetric') and 'sigma' in d:pass # log resistance unchanged by factor 2
    target=y if kind=='current' else np.log(y)
    out=d.copy();out['measured_single_basis']=y; rows=[]; params=[]; fits={}; profiles=[]
    for model,(lg,sg) in MODELS.items():
        nl=ng if lg else 1; ns=ng if sg else 1; k=nl+ns; N=len(y)
        if N<=k+1:raise ValueError('Insufficient rows for AICc')
        lo=np.r_[np.full(nl,.05),np.full(ns,-60.)];hi=np.r_[np.full(nl,2.),np.full(ns,60.)]
        def predict(p):
            lam=p[:nl][gi if lg else np.zeros(N,int)]; scale=np.exp(p[nl:][gi if sg else np.zeros(N,int)])
            if kind=='current':return scale*(kernel(T,e,lam)-kernel(T,-e,lam))
            return -np.log(np.maximum(scale*(kernel(T,e,lam,True)+kernel(T,-e,lam,True)),1e-300))
        def residual(p):return (predict(p)-target)/sig
        results=[]
        for l in (.12,.4,1.1):
            p=np.r_[np.full(nl,l),np.zeros(ns)]; raw=predict(p)
            for j in range(ns):
                ix=(gi==j) if sg else np.ones(N,bool)
                if kind=='current':a=np.sum(raw[ix]*y[ix]/sig[ix]**2)/max(np.sum(raw[ix]**2/sig[ix]**2),1e-300);p[nl+j]=np.log(max(a,1e-25))
                else:p[nl+j]=np.average(raw[ix]-target[ix],weights=1/sig[ix]**2)
            results.append(least_squares(residual,np.clip(p,lo+1e-8,hi-1e-8),bounds=(lo,hi),x_scale='jac',max_nfev=400))
        r=min(results,key=lambda z:z.cost); rss=2*r.cost; p=r.x; sv=np.linalg.svd(r.jac,compute_uv=False); cond=sv[0]/max(sv[-1],1e-300); flags=[]
        if cond>1e4:flags.append('ill_conditioned')
        if np.any(r.active_mask):flags.append('at_bound')
        if not r.success:flags.append('optimizer_failed')
        if np.max(abs(e))<.03:flags.append('near_equilibrium_only')
        if np.ptp(T)>0:flags.append('constant_prefactor_across_T_assumed')
        if rss<1e-20:flags.append('near_exact_fit_AICc_sensitive')
        aicc=(rss if 'sigma' in d else N*np.log(max(rss/N,1e-300)))+2*k+2*k*(k+1)/(N-k-1)
        rows.append(dict(model=model,parameters=k,weighted_RSS=rss,weighted_RMSE=np.sqrt(rss/N),AICc=aicc,jac_condition=cond,flags=';'.join(flags) or 'none'))
        for j,name in enumerate(names):params.append(dict(model=model,group=name,lambda_eV=p[j if lg else 0],I_scale_A=np.exp(p[nl+(j if sg else 0)])))
        pred=predict(p);out[model+'_prediction']=pred if kind=='current' else np.exp(pred); fits[model]=(p.copy(),rss)
        # Fixed-lambda profile, selected model, first or requested group. Refit all remaining parameters.
        if req.get('profile')==model:
            g=req.get('profile_group') or names[0]
            if g not in names:raise ValueError('Unknown profile group')
            idx=names.index(g) if lg else 0; mask=np.arange(k)!=idx
            grid=np.unique(np.r_[np.geomspace(.05,2,25),p[idx]])
            for v in grid:
                def expand(q):a=p.copy();a[idx]=v;a[mask]=q;return a
                pr=least_squares(lambda q:residual(expand(q)),p[mask],bounds=(lo[mask],hi[mask]),x_scale='jac',max_nfev=250)
                profiles.append(dict(model=model,group=g if lg else 'shared',lambda_eV=v,RSS=2*pr.cost,delta_RSS=2*pr.cost-rss,success=bool(pr.success)))
    best=min(z['AICc'] for z in rows)
    for z in rows:z['delta_AICc']=z['AICc']-best
    rows.sort(key=lambda z:z['AICc']); bestmodel=rows[0]['model']; fig,ax=plt.subplots(figsize=(8,4.5))
    use_eta=np.ptp(T)<1e-8 and np.ptp(e)>0
    for j,name in enumerate(names):
        ids=np.flatnonzero(gi==j); xx=e[ids]*1000 if use_eta else ids+1; order=np.argsort(xx); line,=ax.plot(xx,y[ids],'o',mfc='none',label=name);ax.plot(xx[order],out[bestmodel+'_prediction'].to_numpy()[ids][order],'-',color=line.get_color())
    ax.set(xlabel='Overpotential (mV)' if use_eta else 'Observation index',ylabel='Current (A)' if kind=='current' else 'Resistance (ohm)',title='Lowest AICc: '+bestmodel);ax.legend(fontsize=8);plots={'Global MHC comparison':core.fig_png(fig)}
    downloads={'global_models.csv':core.csv(rows),'global_parameters.csv':core.csv(params),'global_predictions.csv':out.to_csv(index=False)}
    if profiles:
        pr=pd.DataFrame(profiles);downloads['lambda_profile.csv']=pr.to_csv(index=False);fig,ax=plt.subplots(figsize=(7,4));ax.semilogx(pr.lambda_eV,pr.delta_RSS,'o-');ax.set(xlabel='Fixed lambda (eV)',ylabel='Delta weighted RSS',title='Conditional profile (not a confidence interval)');plots['Lambda profile']=core.fig_png(fig)
    return dict(rows=rows,parameters=params,plots=plots,downloads=downloads,n=len(y),notes='MHC only; shared vs group-specific parameters. AICc assumes independent residuals; sigma optional on fitting scale. No mechanism proof.')
