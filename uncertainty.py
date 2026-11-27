"""Conditional uncertainty for current/overpotential BV and flat-DOS MHC models.
Not a full CIET model. Known independent Gaussian sigma for likelihood profiles.
Cell-cluster bootstrap is an alternative resampling sensitivity check, not an independent-noise likelihood correction.
"""
import io
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, brentq
from scipy.stats import chi2
from advanced import kernel, MODELS
from mhc_ciet_starter import KB
import core
from matplotlib import pyplot as plt

CONFIGS={**MODELS,'BV_shared':(False,False),'BV_group':(False,True)}

def setup(model,ng):
    lg,sg=CONFIGS[model];bv=model.startswith('BV');nl=0 if bv else ng if lg else 1;ns=ng if sg else 1
    lo=np.r_[np.full(nl,np.log(.05)),np.full(ns,-60.)];hi=np.r_[np.full(nl,np.log(2.)),np.full(ns,30.)]
    def predict(p,T,e,g):
        sc=np.exp(p[nl:][g if sg else np.zeros(len(T),int)])
        if bv:return 2*sc*np.sinh(e/(2*KB*T))
        lam=np.exp(p[:nl][g if lg else np.zeros(len(T),int)])
        return sc*(kernel(T,e,lam)-kernel(T,-e,lam))
    return nl,ns,lg,sg,lo,hi,predict

def fit(model,ng,T,e,g,y,sig,warm=None, fixed=None, thorough=False):
    nl,ns,lg,sg,lo,hi,predict=setup(model,ng);k=len(lo);mask=np.ones(k,bool)
    if fixed is not None:mask[fixed[0]]=False
    def expand(q,p):
        a=p.copy();a[mask]=q
        if fixed is not None:a[fixed[0]]=fixed[1]
        return a
    def res(p):return (predict(p,T,e,g)-y)/sig
    starts=[]
    if warm is not None:starts.append(warm.copy())
    if thorough or warm is None:
        for l in ([.14] if nl==0 else [.08,.25,1.]):
            p=np.r_[np.full(nl,np.log(l)),np.zeros(ns)]
            if fixed is not None:p[fixed[0]]=fixed[1]
            raw=predict(p,T,e,g)
            for j in range(ns):
                ix=g==j if sg else np.ones(len(y),bool);a=np.sum(raw[ix]*y[ix]/sig[ix]**2)/max(np.sum(raw[ix]**2/sig[ix]**2),1e-300);p[nl+j]=np.log(max(a,1e-25))
            starts.append(p)
    opts=[]
    for p in starts:
        p=np.clip(p,lo+1e-9,hi-1e-9)
        if fixed is not None:p[fixed[0]]=fixed[1]
        if not np.any(mask):
            raise ValueError('No free parameters')
        r=least_squares(lambda q:res(expand(q,p)),p[mask],bounds=(lo[mask],hi[mask]),x_scale='jac',max_nfev=250)
        pp=expand(r.x,p);opts.append((r,pp))
    r,p=min(opts,key=lambda a:a[0].cost if a[0].success else np.inf) if any(a[0].success for a in opts) else min(opts,key=lambda a:a[0].cost)
    sv=np.linalg.svd(r.jac,compute_uv=False);cond=sv[0]/max(sv[-1],1e-300);bound=bool(np.any(np.minimum(p[mask]-lo[mask],hi[mask]-p[mask])<1e-4))
    return dict(p=p,rss=2*r.cost,success=bool(r.success),bound=bound,condition=cond,predict=predict,nl=nl,ns=ns,lg=lg,sg=sg,k=k)

def read(req):
    if req.get('confirmed') is not True:raise ValueError('Confirm matched electrode, Li filling fraction, corrected Faradaic current and area basis.')
    d=pd.read_csv(io.StringIO(req['text'].lstrip('\ufeff')))
    if not {'group','T_C','eta_mV','I_A'}.issubset(d.columns):raise ValueError('Required columns: group,T_C,eta_mV,I_A[,sigma,cell_id,theta]')
    if d.group.isna().any():raise ValueError('Missing group')
    group=d.group.astype(str).str.strip();names=sorted(group.unique());ng=len(names);g=pd.Categorical(group,categories=names).codes
    T=d.T_C.to_numpy(float)+273.15;e=d.eta_mV.to_numpy(float)/1000;y=d.I_A.to_numpy(float);N=len(y)
    if not 2<=ng<=6 or N>250 or '' in names or min(np.bincount(g))<4 or N<=2*ng+1:raise ValueError('2–6 groups, >=4 points/group, <=250 rows, sufficient rows for AICc')
    if not np.isfinite(np.r_[T,e,y]).all() or np.any((T<220)|(T>430)) or np.any(abs(e)>.5) or not np.any(y):raise ValueError('Finite nonzero current, T 220–430 K, |eta| <=500 mV required')
    if 'theta' in d:
        th=d.theta.to_numpy(float)
        if not np.isfinite(th).all() or np.any((th<0)|(th>1)) or np.ptp(th)>1e-4:raise ValueError('One matched Li filling fraction per analysis')
    if 'sigma' in d:sig=d.sigma.to_numpy(float);noise='CSV sigma, A'
    else:
        if req.get('sigma_A') is None:raise ValueError('Provide sigma column or assumed SD in A')
        sig=np.full(N,float(req['sigma_A']));noise='User assumed sigma, A (not independently measured)'
    if not np.isfinite(sig).all() or np.any(sig<=0):raise ValueError('Positive finite sigma required')
    return d,names,T,e,g,y,sig,noise

def analyze(req):
    d,names,T,e,g,y,sig,noise=read(req);ng=len(names);N=len(y)
    B=int(req.get('draws',100));seed=int(req.get('seed',2026));mode=req.get('bootstrap','parametric');temp=float(req.get('predict_T_C',25))+273.15;emin=float(req.get('eta_min_mV',-150));emax=float(req.get('eta_max_mV',150));cap=float(req.get('max_abs_I_A',.05))
    if not 20<=B<=300 or not 0<=seed<=2**32-1 or mode not in ('parametric','cell') or not np.isfinite([temp,emin,emax,cap]).all() or not 220<=temp<=430 or not -500<=emin<emax<=500 or cap<=0:raise ValueError('Check bootstrap draws (20–300), seed, prediction range, temperature and current limit')
    clusters=[]
    if mode=='cell':
        if 'cell_id' not in d or d.cell_id.isna().any() or (d.cell_id.astype(str).str.strip()=='').any():raise ValueError('Cell bootstrap requires cell_id for every row')
        for j in range(ng):
            ids=d.cell_id.astype(str).str.strip().to_numpy();blocks=[np.flatnonzero((g==j)&(ids==cid)) for cid in sorted(set(ids[g==j]))]
            if len(blocks)<3:raise ValueError('Cell bootstrap requires >=3 independent cells per group (prefer >=5)')
            clusters.append(blocks)
    fits={m:fit(m,ng,T,e,g,y,sig,thorough=True) for m in CONFIGS};rows=[]
    for m,v in fits.items():
        k=v['k'];a=v['rss']+2*k+2*k*(k+1)/(N-k-1)
        rows.append(dict(model=m,k=k,chi2=v['rss'],reduced_chi2=v['rss']/(N-k),AICc=a,success=v['success'],at_bound=v['bound'],jac_condition=v['condition']))
    ok=sorted([r for r in rows if r['success']],key=lambda r:r['AICc'])
    if not ok:raise ValueError('No converged model')
    best=ok[0]['model'];base=ok[0]['AICc'];selected=req.get('model','auto');selected=best if selected=='auto' else selected
    if selected not in fits or not fits[selected]['success']:raise ValueError('Selected model did not converge or is unknown')
    for r in rows:r['delta_AICc']=r['AICc']-base if r['success'] else None
    rows.sort(key=lambda r:(r['delta_AICc'] is None,r['delta_AICc'] or 0))
    # Optional pairwise comparison with another converged model. All six point fits are always returned.
    runner=req.get('compare','auto');runner=next((r['model'] for r in ok if r['model']!=selected),None) if runner=='auto' else (None if runner=='none' else runner)
    if runner is not None and (runner==selected or runner not in fits or not fits[runner]['success']):raise ValueError('Choose a different converged comparison model')
    models=[selected]+([runner] if runner else []);rng=np.random.default_rng(seed)
    es=np.linspace(emin,emax,101)/1000;ce=np.tile(es,ng);cg=np.repeat(np.arange(ng),len(es));cT=np.full(len(ce),temp);cs=np.array([np.median(sig[g==j]) for j in cg]);noise_draw=rng.normal(size=(B,len(ce)))*cs
    # Shared draws across pairwise models reduce Monte Carlo variation; not a joint posterior.
    Z=rng.normal(size=(B,N));indices=[]
    if mode=='cell':
        for b in range(B):indices.append(np.concatenate([np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))]) for blocks in clusters]))
    samples=[];pars=[];bands=[];diags=[];band_by_model={};notes=[noise,'Known-sigma independent Gaussian likelihood; AICc and profile thresholds conditional on this assumption. Cell bootstrap does not repair likelihood for within-cell correlations.','Only symmetric BV (alpha=0.5) and flat-DOS MHC, constant scale across T; no full CIET, no independent ion-transfer energy or electronic coupling identification.','Percentile intervals are model-conditional; no model-selection adjustment. Prediction intervals add assumed independent measurement noise (group median sigma); not simultaneous bands or guaranteed coverage.']
    if mode=='cell':notes.append('Cell-cluster resampling by group; entire independent cell records are resampled with replacement. Few cells or unmatched experimental grids can make intervals unstable.')
    notes.append('Interval diagnostics flag >=2.5% bound hits, >=10% weak fits, >10% failed draws, or weak/bound/poor original fit. These are heuristic safeguards, not formal coverage tests.')
    if B<100:notes.append('Fewer than 100 draws: tail quantiles are coarse; use 200–300 for sensitivity checking.')
    if np.ptp(T)>0:notes.append('All models assume temperature-independent scale; test this assumption before physical interpretation.')
    for m in models:
        f=fits[m];p=f['p'];pred=f['predict'];mu=pred(p,T,e,g);arr=[];preds=[];pnoise=[];nb=0;nf=0;weak=0
        for b in range(B):
            ix=indices[b] if mode=='cell' else np.arange(N);yb=y[ix] if mode=='cell' else mu+sig*Z[b]
            try:
                z=fit(m,ng,T[ix],e[ix],g[ix],yb,sig[ix],warm=p)
                if not z['success']:z=fit(m,ng,T[ix],e[ix],g[ix],yb,sig[ix],warm=p,thorough=True)
                if not z['success']:nf+=1;continue
                q=z['p'];pr=pred(q,cT,ce,cg)
                if not np.isfinite(pr).all():nf+=1;continue
                arr.append(q);preds.append(pr);pnoise.append(pr+noise_draw[b]);nb+=int(z['bound']);weak+=int(z['condition']>1e4)
                for j,n in enumerate(names):samples.append(dict(model=m,draw=b,group=n,lambda_eV=None if f['nl']==0 else np.exp(q[j if f['lg'] else 0]),scale_A=np.exp(q[f['nl']+(j if f['sg'] else 0)]),at_bound=z['bound'],jac_condition=z['condition']))
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError):nf+=1
        n=len(arr);reliable=n>=max(20,int(.9*B)) and nb/max(n,1)<.025 and weak/max(n,1)<.1 and not f['bound'] and f['condition']<=1e4 and f['rss']/(N-f['k'])<=4
        diags.append(dict(model=m,requested=B,successful=n,failed=nf,at_bound=nb,weak=weak,interval_status='conditional' if reliable else 'exploratory / warning'))
        if n<10:notes.append(m+': fewer than 10 successful draws; intervals withheld');continue
        arr=np.asarray(arr);pqs=np.quantile(np.asarray(preds),[.025,.5,.975],axis=0);oqs=np.quantile(np.asarray(pnoise),[.025,.5,.975],axis=0);absq=np.quantile(np.abs(pnoise),.975,axis=0);band_by_model[m]=(pqs,oqs,absq,reliable)
        for j,name in enumerate(names):
            for label,idx in ([('scale_A',f['nl']+(j if f['sg'] else 0))]+([('lambda_eV',j if f['lg'] else 0)] if f['nl'] else [])):
                a=np.exp(arr[:,idx]);q=np.quantile(a,[.025,.5,.975]);pars.append(dict(model=m,group=name,parameter=label,estimate=np.exp(p[idx]),p025=q[0],median=q[1],p975=q[2],status='conditional' if reliable else 'exploratory / warning'))
        point=pred(p,cT,ce,cg)
        for i in range(len(ce)):
            j=cg[i];ex=bool(cT[i]<T[g==j].min()-1e-8 or cT[i]>T[g==j].max()+1e-8 or ce[i]<e[g==j].min()-1e-8 or ce[i]>e[g==j].max()+1e-8)
            bands.append(dict(model=m,group=names[j],T_C=temp-273.15,eta_mV=ce[i]*1000,I_fit_A=point[i],mean_p025_A=pqs[0,i],mean_p50_A=pqs[1,i],mean_p975_A=pqs[2,i],obs_p025_A=oqs[0,i],obs_p50_A=oqs[1,i],obs_p975_A=oqs[2,i],abs_obs_p975_A=absq[i],extrapolation=ex,status='conditional' if reliable else 'exploratory / warning'))
    # Selected lambda profile with known sigma. Bounds and grid are reported, not mistaken for exact CI.
    profiles=[];profile_summary=[];f=fits[selected];threshold=float(chi2.ppf(.95,1));p=f['p']
    if f['nl']:
        pg=req.get('profile_group') or names[0]
        if pg not in names:raise ValueError('Unknown profile group')
        idx=names.index(pg) if f['lg'] else 0;label=pg if f['lg'] else 'shared';v0=np.exp(p[idx]);grid=np.unique(np.r_[np.geomspace(.05,2,29),np.clip(v0*np.exp(np.linspace(-.25,.25,21)),.05,2),v0]);grid.sort()
        cache={}
        def profile_at(val):
            val=float(val)
            if val not in cache:
                z=fit(selected,ng,T,e,g,y,sig,warm=p,fixed=(idx,np.log(val)),thorough=True)
                cache[val]=dict(model=selected,group=label,lambda_eV=val,chi2=z['rss'],delta_chi2=z['rss']-f['rss'],success=z['success'])
            return cache[val]
        for val in grid:profile_at(val)
        pr=pd.DataFrame(sorted(cache.values(),key=lambda r:r['lambda_eV']));good=pr.success & (pr.delta_chi2<=threshold);below=pr[good];neg=pr.delta_chi2.min()<-1e-4
        disconnected=bool(np.any(np.diff(np.flatnonzero(good))>1));touch=bool(good.iloc[0] or good.iloc[-1]);cross=[None,None]
        def objective(v):
            z=profile_at(v)
            if not z['success']:raise ValueError('profile optimization failed')
            return z['delta_chi2']-threshold
        if len(below) and not disconnected and pr.success.all() and not neg:
            ids=np.flatnonzero(good)
            for j,(a,b) in enumerate([(ids[0]-1,ids[0]),(ids[-1],ids[-1]+1)]):
                if a>=0 and b<len(pr):
                    try:cross[j]=brentq(objective,float(pr.lambda_eV.iloc[a]),float(pr.lambda_eV.iloc[b]),xtol=1e-7)
                    except (ValueError,RuntimeError):pass
        profiles.extend(sorted(cache.values(),key=lambda r:r['lambda_eV']))
        neg=any(z['delta_chi2']<-1e-4 for z in cache.values())
        status='conditional Wilks approximation' if all(v is not None for v in cross) and not neg and not disconnected and not touch and not f['bound'] and f['condition']<=1e4 and f['rss']/(N-f['k'])<=4 and mode=='parametric' else 'exploratory / warning'
        profile_summary.append(dict(model=selected,group=label,lambda_fit_eV=v0,grid_support_low_eV=below.lambda_eV.min() if len(below) else None,grid_support_high_eV=below.lambda_eV.max() if len(below) else None,threshold_crossing_low_eV=cross[0],threshold_crossing_high_eV=cross[1],threshold=threshold,touches_grid_limit=touch,disconnected=disconnected,better_profile_minimum_found=bool(neg),status=status))
        notes.append('Profile support = tested grid points with delta chi2 <= 3.841; bracketed threshold crossings refined numerically. Null crossing = unresolved or beyond parameter bounds. Wilks approximation requires regular interior identifiable parameters and correct likelihood. Boundary, disconnected, nonconverged and better-minimum cases flagged; coarse initial grid may miss remote minima.')
    # Predictive interval gap is a pairwise diagnostic, not optimal-design proof or a safety limit.
    candidates=[]
    if runner and selected in band_by_model and runner in band_by_model:
        _,a,ac,ar=band_by_model[selected];_,b,bc,br=band_by_model[runner]
        for i in range(len(ce)):
            j=cg[i];gap=max(0.,a[0,i]-b[2,i],b[0,i]-a[2,i]);ex=bool(temp<T[g==j].min()-1e-8 or temp>T[g==j].max()+1e-8 or ce[i]<e[g==j].min()-1e-8 or ce[i]>e[g==j].max()+1e-8);already=bool(np.any((g==j)&np.isclose(T,temp,atol=1e-7,rtol=0)&np.isclose(e,ce[i],atol=1e-9,rtol=0)))
            candidates.append(dict(group=names[j],T_C=temp-273.15,eta_mV=ce[i]*1000,model_a=selected,model_b=runner,predictive_gap_A=gap,gap_over_sigma=gap/cs[i],max_pair_abs_I_p975_A=max(ac[i],bc[i]),within_pair_current_screen=bool(max(ac[i],bc[i])<=cap),extrapolation=ex,already_measured=already,intervals_reliable=bool(ar and br)))
    cand=pd.DataFrame(candidates);short=[]
    if len(cand):short=cand[cand.within_pair_current_screen & ~cand.already_measured & cand.intervals_reliable & (cand.predictive_gap_A>0)].sort_values('gap_over_sigma',ascending=False).head(12).to_dict('records')
    notes.append('Pairwise candidate screening only: gap between pointwise observation intervals and 97.5th percentile absolute current under the two fitted models. Does not establish safe cell voltage/current or account for other models, transport, side reactions or repeated-testing multiplicity. No candidate is recommended when intervals are flagged or overlap.')
    figs={}
    if bands:
        bd=pd.DataFrame(bands);fig,axes=plt.subplots(ng,1,figsize=(8,3.1*ng),squeeze=False)
        for j,name in enumerate(names):
            ax=axes[j,0];ix=(g==j)&np.isclose(T,temp,atol=.01,rtol=0);ax.errorbar(e[ix]*1000,y[ix]*1000,yerr=sig[ix]*1000,fmt='o',mfc='none',label='data ± sigma',color='black')
            for m in models:
                s=bd[(bd.model==m)&(bd.group==name)];
                if s.empty:continue
                x=s.eta_mV.to_numpy();line,=ax.plot(x,s.I_fit_A.to_numpy()*1000,label=m);ax.fill_between(x,s.obs_p025_A.to_numpy()*1000,s.obs_p975_A.to_numpy()*1000,color=line.get_color(),alpha=.10);ax.fill_between(x,s.mean_p025_A.to_numpy()*1000,s.mean_p975_A.to_numpy()*1000,color=line.get_color(),alpha=.24)
            ax.set(title=name+' | '+str(round(temp-273.15,2))+' C',xlabel='eta (mV)',ylabel='Current (mA)');ax.legend(fontsize=8)
        figs['Pointwise intervals (dark: fitted mean; light: future observation)']=core.fig_png(fig)
    if profiles:
        fig,ax=plt.subplots(figsize=(7,4));pr=pd.DataFrame(profiles);ax.semilogx(pr.lambda_eV,pr.delta_chi2,'o-',ms=3);ax.axhline(threshold,ls='--',color='gray',label='Wilks 95% (conditional)');ax.set(xlabel='lambda (eV)',ylabel='Delta chi-square',title=selected+' | '+profile_summary[0]['group']);ax.legend();figs['Lambda profile']=core.fig_png(fig)
    return dict(best_model=best,selected_model=selected,comparison_model=runner,rows=rows,parameters=pars,diagnostics=diags,profile=profile_summary,candidates=short,notes=notes,plots=figs,downloads={'models.csv':core.csv(rows),'bootstrap_diagnostics.csv':core.csv(diags),'parameter_intervals.csv':core.csv(pars),'bootstrap_draws.csv':core.csv(samples),'prediction_intervals.csv':core.csv(bands),'lambda_profile.csv':core.csv(profiles),'profile_summary.csv':core.csv(profile_summary),'pairwise_candidates.csv':cand.to_csv(index=False)})
