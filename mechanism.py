"""Conditional model discrimination and one-point experimental design. Not full CIET."""
import io
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from advanced import kernel, MODELS
from mhc_ciet_starter import KB
import core
from matplotlib import pyplot as plt


def range2(req,key):
    a=np.asarray(req[key],float)
    if a.shape!=(2,) or not np.isfinite(a).all() or not 0<a[0]<=a[1]:
        raise ValueError(key+': positive ordered lower/upper required')
    return a


def rion_range(req):
    if req.get('matched') is not True:raise ValueError('Matched electrode geometry / structure and comparable temperature required. Do not transfer N86 values to SC-NCM811.')
    r=range2(req,'blocking_Rion_single_ohm'); kb=range2(req,'blocking_k_mScm'); kl=range2(req,'lib_k_mScm'); m=range2(req,'structure_multiplier')
    low=float(r[0]*kb[0]/kl[1]*m[0]); high=float(r[1]*kb[1]/kl[0]*m[1]);
    return dict(lower=low,upper=high,cell_lower=2*low,cell_upper=2*high,notes='Interval propagation, not a confidence interval; extremes assume independent admissible ranges. Structure multiplier represents conditional geometry/wetting differences. Do not transfer across unrelated electrodes. Recompute at each temperature.')


def design(req):
    if req.get('confirmed') is not True:raise ValueError('Confirm corrected Faradaic current, same electrode and Li filling fraction, and user-validated experimental limits.')
    d=pd.read_csv(io.StringIO(req['text'].lstrip('\ufeff')))
    needed=['group','T_C','eta_mV','I_A']
    if any(c not in d for c in needed):raise ValueError('Required columns: group,T_C,eta_mV,I_A[,sigma] (sigma in A)')
    if d.group.isna().any():raise ValueError('Missing group')
    names=sorted(d.group.astype(str).str.strip().unique());g=pd.Categorical(d.group.astype(str).str.strip(),categories=names).codes
    ng=len(names); N=len(d)
    if not 2<=ng<=8 or not 4*ng<=N<=400 or '' in names or np.min(np.bincount(g))<4:raise ValueError('2–8 groups, >=4 points/group, <=400 rows.')
    T=d.T_C.to_numpy(float)+273.15;e=d.eta_mV.to_numpy(float)/1000;y=d.I_A.to_numpy(float)
    if not np.isfinite(np.r_[T,e,y]).all() or np.any((T<220)|(T>430)) or np.any(abs(e)>.5) or not np.any(y):raise ValueError('Finite nonzero current; T 220–430 K; |eta| <= 500 mV')
    if 'theta' in d:
        th=d.theta.to_numpy(float)
        if not np.isfinite(th).all() or np.any((th<0)|(th>1)) or np.ptp(th)>1e-4:raise ValueError('Use one matched Li filling fraction per analysis.')
    if 'sigma' in d: sig=d.sigma.to_numpy(float);noise_source='CSV sigma (assumed known independent Gaussian SD)'
    else:
        if req.get('sigma_A') is None:raise ValueError('Provide sigma column or assumed SD in A.')
        sd=float(req['sigma_A']);sig=np.full(N,sd);noise_source='User-specified assumed independent Gaussian SD (not measured)'
    if not np.isfinite(sig).all() or np.any(sig<=0):raise ValueError('sigma must be positive in A')
    if N<=2*ng+1:raise ValueError('Too few observations for AICc')
    ts=np.asarray(req['candidate_T_C'],float)+273.15; emin=float(req['eta_min_mV']);emax=float(req['eta_max_mV']);step=float(req['eta_step_mV']); cap=float(req['max_abs_I_A']); cutoff=float(req.get('delta_cutoff',10))
    if ts.ndim!=1 or not 1<=len(ts)<=15 or not np.isfinite(np.r_[ts,emin,emax,step,cap,cutoff]).all() or np.any((ts<220)|(ts>430)) or not -500<=emin<emax<=500 or not 5<=step<=200 or cap<=0 or not 0<=cutoff<=50:raise ValueError('Check candidate temperature, overpotential range, step, current cap and AICc cutoff.')
    es=np.arange(emin,emax+1e-8,step);es=np.unique(np.r_[es,emax]);es=es[abs(es)>1e-9]/1000
    if len(es)*len(ts)*ng>10000:raise ValueError('Too many candidates; use larger eta step or fewer temperatures')
    cT,ce,cg=map(np.ravel,np.meshgrid(np.unique(ts),es,np.arange(ng),indexing='ij'));cg=cg.astype(int)
    # Fit log(lambda), log(scale) with physical lambda range. BV has fixed alpha=0.5, group-specific i0.
    configs={**MODELS,'BV_shared':(False,False),'BV_group':(False,True)};fits={}; rows=[];pars=[];out=d.copy()
    for model,(lg,sg) in configs.items():
        bv=model.startswith('BV');nl=0 if bv else ng if lg else 1; ns=ng if sg else 1;k=nl+ns
        lo=np.r_[np.full(nl,np.log(.05)),np.full(ns,-60.)];hi=np.r_[np.full(nl,np.log(2.)),np.full(ns,30.)]
        def prediction(p,t,eta,gi):
            scale=np.exp(p[nl:][gi if sg else np.zeros(len(t),int)])
            if bv:return scale*2*np.sinh(eta/(2*KB*t))
            lam=np.exp(p[:nl][gi if lg else np.zeros(len(t),int)])
            return scale*(kernel(t,eta,lam)-kernel(t,-eta,lam))
        def residual(p):return (prediction(p,T,e,g)-y)/sig
        options=[]
        for l in ([.14] if bv else [.08,.25,1.]):
            p=np.r_[np.full(nl,np.log(l)),np.zeros(ns)]; raw=prediction(p,T,e,g)
            for j in range(ns):
                ix=g==j if sg else np.ones(N,bool); a=np.sum(raw[ix]*y[ix]/sig[ix]**2)/max(np.sum(raw[ix]**2/sig[ix]**2),1e-300);p[nl+j]=np.log(max(a,1e-25))
            options.append(least_squares(residual,np.clip(p,lo+1e-8,hi-1e-8),bounds=(lo,hi),x_scale='jac',max_nfev=350))
        r=min(options,key=lambda v:v.cost);p=r.x;rss=2*r.cost; J=r.jac;_,sv,V=np.linalg.svd(J,full_matrices=False); rank=int(np.sum(sv>sv[0]*1e-8)) if sv[0]>0 else 0;cond=sv[0]/sv[-1] if sv[-1]>0 else np.inf
        bound=bool(np.any(np.minimum(p-lo,hi-p)<1e-4));flags=[]
        if bound:flags.append('at_bound')
        if rank<k or cond>1e4:flags.append('weak_identifiability')
        if not r.success:flags.append('optimizer_failed')
        if rss/(N-k)>4:flags.append('poor_fit_relative_to_sigma')
        if np.max(abs(e))<.03:flags.append('near_equilibrium_only')
        if np.ptp(T)>0:flags.append('T_independent_scale_assumed')
        cov=(V.T*(1/sv**2))@V if rank==k and not bound and r.success and cond<=1e4 and rss/(N-k)<=4 else None
        aicc=rss+2*k+2*k*(k+1)/(N-k-1)
        rows.append(dict(model=model,k=k,chi2=rss,reduced_chi2=rss/(N-k),AICc=aicc,jac_condition=cond,rank=rank,flags='; '.join(flags) or 'none'))
        for j,n in enumerate(names):
            il=j if lg else 0;ip=nl+(j if sg else 0); lam=None if bv else np.exp(p[il]);sc=np.exp(p[ip]);corr=None if bv or cov is None else cov[il,ip]/np.sqrt(cov[il,il]*cov[ip,ip]);
            pars.append(dict(model=model,group=n,lambda_eV=lam,scale_A=sc,scale_definition='i0' if bv else 'MHC I_scale',lambda_local_SD_eV=None if bv or cov is None else lam*np.sqrt(cov[il,il]),log_scale_local_SD=None if cov is None else np.sqrt(cov[ip,ip]),lambda_logscale_correlation=corr))
        pred=prediction(p,T,e,g);out[model+'_I_A']=pred
        cp=prediction(p,cT,ce,cg); cj=[]
        for j in range(k):
            pp=p.copy();pm=p.copy();pp[j]+=1e-4;pm[j]-=1e-4;cj.append((prediction(pp,cT,ce,cg)-prediction(pm,cT,ce,cg))/(2e-4))
        fits[model]=dict(cp=cp,cj=np.array(cj).T,sv=sv,V=V,rank=rank,k=k,success=bool(r.success),bound=bound,cond=cond,cov=cov)
    good=[x for x in rows if fits[x['model']]['success']]
    if not good:raise ValueError('No optimizer converged')
    best=min(good,key=lambda z:z['AICc']);bestm=best['model'];a=best['AICc']
    for row in rows:row['delta_AICc']=row['AICc']-a if fits[row['model']]['success'] else None
    rows.sort(key=lambda z:(z['delta_AICc'] is None,z['delta_AICc'] or 0)); viable=[z['model'] for z in good if z['AICc']-a<=cutoff]; predictions=np.array([fits[m]['cp'] for m in viable]);
    # Candidate noise: median measured sigma per group; prediction disagreement standardized by it.
    cs=np.array([np.median(sig[g==j]) for j in cg]);spread=np.ptp(predictions,axis=0)/cs
    # Expected one-point log-det Fisher gain conditional on best model. No score for rank-deficient / bound fits.
    b=fits[bestm]; info=np.full(len(cT),np.nan)
    if b['cov'] is not None:
        jac=b['cj']/cs[:,None];info=np.log1p(np.maximum(0,np.einsum('ij,jk,ik->i',jac,b['cov'],jac)))
    table=pd.DataFrame(dict(group=np.array(names)[cg],T_C=cT-273.15,eta_mV=ce*1000,assumed_sigma_A=cs,spread_in_sigma=spread,local_logdet_gain=info,max_abs_predicted_I_A=np.max(abs(predictions),axis=0)))
    for m,v in fits.items():table[m+'_I_A']=v['cp']
    # All viable model predictions must be below user cap. Candidate outside observed T or eta is extrapolation.
    table['within_current_cap']=table.max_abs_predicted_I_A<=cap
    table['extrapolation']=[bool(t<T[g==j].min()-1e-8 or t>T[g==j].max()+1e-8 or q<e[g==j].min()-1e-8 or q>e[g==j].max()+1e-8) for t,q,j in zip(cT,ce,cg)]
    table['already_measured']=[bool(np.any((g==j)&np.isclose(T,t,atol=1e-7,rtol=0)&np.isclose(e,q,atol=1e-8,rtol=0))) for t,q,j in zip(cT,ce,cg)]
    avail=table[table.within_current_cap & ~table.already_measured].copy();cols=['group','T_C','eta_mV','spread_in_sigma','local_logdet_gain','max_abs_predicted_I_A','extrapolation'];disc=avail.sort_values('spread_in_sigma',ascending=False).head(12)[cols] if len(viable)>1 else avail.iloc[:0][cols];inf=avail.dropna(subset=['local_logdet_gain']).sort_values('local_logdet_gain',ascending=False).head(12)[cols]
    fig,ax=plt.subplots(figsize=(8,4));ax.bar([r['model'] for r in rows if r['delta_AICc'] is not None],np.log10(1+np.array([r['delta_AICc'] for r in rows if r['delta_AICc'] is not None])));ax.set(ylabel='log10(1 + delta AICc)',title='Conditional model comparison')
    notes=[noise_source,'Only MHC and symmetric BV (alpha=0.5); not full CIET. Common active area, SOC and corrected Faradaic currents assumed. MHC scale and BV i0 are not the same parameter.','AICc uses known sigma and a conventional small-sample penalty; results conditional on noise model. Local SD and correlation are linearized, not profile confidence intervals.','Candidate ranking is one measurement at a time, using group median sigma. Disagreement uses fitted point predictions, not predictive intervals; weakly identified or extrapolated models can inflate it. No transport, side reaction or absolute electrode potential limits modeled. Verify voltage window and instrument compliance independently.','Temperature and eta extrapolation flagged; all models assume T-independent scale. Repeat measurements excluded from rankings, retained in full CSV.']
    if len(viable)==1:notes.append('Only one model within selected delta AICc cutoff: no model-disagreement ranking. Try a justified alternate cutoff or use information ranking.')
    if b['cov'] is None:notes.append('Information ranking suppressed: best-fit covariance not reliable (rank, condition, bound, convergence or residual criterion).')
    if avail.empty:notes.append('No new candidate within user current cap.')
    return dict(rows=rows,parameters=pars,best_model=bestm,viable_models=viable,discrimination=disc.to_dict('records'),information=inf.to_dict('records'),notes=notes,plots={'Model comparison':core.fig_png(fig)},downloads={'models.csv':core.csv(rows),'parameters.csv':core.csv(pars),'predictions.csv':out.to_csv(index=False),'all_candidates.csv':table.to_csv(index=False),'model_discrimination.csv':disc.to_csv(index=False),'information_gain.csv':inf.to_csv(index=False)})
