"""Literature limiting CIET models, anodic-positive convention.
Bazant FD 2023 DOI 10.1039/D3FD00108C eqs 9,20,160; Zhang preprint v2 eqs 3–9.
No arbitrary landscape or crossover implementation. Reference scale is effective A.
"""
import io
import numpy as np
import pandas as pd
from scipy.special import expit, erfc
from scipy.optimize import least_squares
import core
from matplotlib import pyplot as plt
KB=8.617333262145e-5
TREF=298.15

def rates(T, eta, theta, activity, lam, w, barrier, scale, model='ECIT', alpha=.5):
    """T kelvin, eta volts vs local equilibrium, energies eV, scale A at 298.15 K.
    Returns anodic and cathodic partial currents (positive magnitudes), net anodic A.
    ICET scale absorbs temperature-independent coupling/lambda factors; sqrt(T/Tref).
    """
    T,e,x,a,l,w,b,s=np.broadcast_arrays(*map(lambda v:np.asarray(v,float),(T,eta,theta,activity,lam,w,barrier,scale)))
    t=KB*T; z=e/t; c=expit(np.log(a)-w/t); c=np.clip(c,1e-300,1.)
    f=z+np.log(c/x); amp=s*np.exp(-b*(1/t-1/(KB*TREF)))*(1-x)
    if model=='ECIT':
        L=l/t; q=.5*erfc((L-np.sqrt(1+np.sqrt(L)+f*f))/(2*np.sqrt(L)))
        ox=amp*q*x*expit(f); red=amp*q*c*expit(-f)
    elif model=='ICET':
        i0=amp*np.sqrt(T/TREF)*c**(1-alpha)*x**alpha
        ox=i0*np.exp((1-alpha)*z); red=i0*np.exp(-alpha*z)
    else:raise ValueError('Unknown regime')
    # Avoid cancellation near equilibrium; ratio ox/red=exp(z).
    net=np.where(z>=0,ox*(-np.expm1(-np.maximum(z,0))),red*np.expm1(np.minimum(z,0)))
    return ox,red,net,c,f

def read_data(req):
    if req.get('confirmed') is not True:raise ValueError('Confirm local equilibrium-referenced eta, anodic-positive Faradaic current and matched electrode geometry.')
    d=pd.read_csv(io.StringIO(req['text'].lstrip('\ufeff')))
    cols=['group','T_C','eta_mV','theta','a_Li','I_A','sigma']
    if any(k not in d for k in cols):raise ValueError('Required: '+','.join(cols)+' (sigma in A, a_Li dimensionless activity, NOT molarity)')
    if d.group.isna().any():raise ValueError('Missing group')
    d['group']=d.group.astype(str).str.strip(); names=sorted(d.group.unique()); g=pd.Categorical(d.group,categories=names).codes
    T,e,x,a,y,sig=[d[k].to_numpy(float) for k in cols[1:]];T+=273.15;e/=1000
    if '' in names or not 1<=len(names)<=6 or len(d)>600 or min(d.group.value_counts())<8:raise ValueError('1–6 groups, 8 or more observations/group, maximum 600 rows')
    if not np.isfinite(np.r_[T,e,x,a,y,sig]).all() or np.any((T<220)|(T>430)) or np.any(abs(e)>.5) or np.any((x<=0)|(x>=1)) or np.any(a<=0) or np.any(sig<=0) or not np.any(y):raise ValueError('Finite values; 220–430 K; |eta|<=500 mV; 0<theta<1; a_Li,sigma>0; nonzero current required')
    if not np.any(e>0) or not np.any(e<0):raise ValueError('Both anodic and cathodic overpotentials required for this fitting workflow')
    return d,names,g,T,e,x,a,y,sig

def fit(req):
    d,names,g,T,e,x,a,y,sig=read_data(req);N=len(y);ng=len(names);multiT=np.ptp(T)>1e-6
    # Fixed zero thermal slope when single T; scale then effectively at the measurement temperature.
    configs={'ECIT_shared':set(),'ECIT_scale':{'scale'},'ECIT_lambda':{'lambda'},'ECIT_adsorption':{'w'},'ECIT_barrier':{'barrier'},'ECIT_barrier_common_attempt':{'barrier'},'ECIT_full':{'lambda','w','barrier','scale'},'ICET_group':{'scale','w','barrier'}}
    if ng==1:configs={'ECIT_shared':set(),'ICET_group':set()}
    if not multiT:
        configs.pop('ECIT_barrier',None);configs.pop('ECIT_barrier_common_attempt',None)
    # ICET alpha shared and fitted; lambda not identified independently in that limit.
    rows=[];pars=[];out=d.copy();fitted={}
    for model,diff in configs.items():
        ic=model.startswith('ICET'); keys=(['alpha'] if ic else ['lambda'])+['w']+(['barrier'] if multiT else [])+['scale']
        spec=[];lo=[];hi=[];init=[]
        bounds={'lambda':(.03,2.,.14),'w':(-.30,.30,0.),'barrier':(0.,1.,.08),'scale':(-40.,20.,-4.),'alpha':(.1,.9,.5)}
        for key in keys:
            n=ng if key in diff else 1; j=len(lo); spec.append((key,slice(j,j+n),n)); l,h,v=bounds[key];lo.extend([l]*n);hi.extend([h]*n);init.extend([v]*n)
        lo=np.array(lo);hi=np.array(hi);init=np.array(init);k=len(lo)
        if N<=k+1:continue
        def unpack(p,gi):
            v={'lambda':.14,'barrier':0.,'alpha':.5}
            for key,sl,n in spec:
                ar=p[sl];v[key]=ar[gi] if n>1 else ar[0]
            v['scale']=np.exp(v['scale'])
            if model=='ECIT_barrier_common_attempt':
                bs=next(sl for key,sl,n in spec if key=='barrier');v['scale']=v['scale']*np.exp(-(v['barrier']-p[bs.start])/(KB*TREF))
            return v
        def pred(p,t=T,eta=e,th=x,act=a,gi=g):
            v=unpack(p,gi);return rates(t,eta,th,act,v['lambda'],v['w'],v['barrier'],v['scale'],'ICET' if ic else 'ECIT',v['alpha'])[2]
        def residual(p):return (pred(p)-y)/sig
        opts=[]
        for start_l,start_w in [( .14,0.),(.45,-.05),(.07,.05),(.14,-.12),(.8,.12)]:
            p=init.copy()
            for key,sl,n in spec:
                if key=='lambda':p[sl]=start_l
                if key=='w':p[sl]=start_w
                if key=='scale':
                    p[sl]=0.;raw=pred(p)
                    for j in range(n):
                        ix=(g==j) if n>1 else np.ones(N,bool);u=raw[ix]/sig[ix];v=y[ix]/sig[ix];p[sl.start+j]=np.log(max(np.dot(u,v)/max(np.dot(u,u),1e-300),1e-16))
            opts.append(least_squares(residual,np.clip(p,lo+1e-8,hi-1e-8),bounds=(lo,hi),x_scale='jac',max_nfev=600))
        r=min(opts,key=lambda q:q.cost);p=r.x;rss=2*r.cost;sv=np.linalg.svd(r.jac,compute_uv=False);rank=int(np.sum(sv>sv[0]*1e-8)) if sv[0]>0 else 0;cond=sv[0]/max(sv[-1],1e-300);flags=[]
        if not r.success:flags.append('optimizer_failed')
        if np.any(np.minimum(p-lo,hi-p)<1e-5):flags.append('at_bound')
        if rank<k or cond>1e4:flags.append('weak_identifiability')
        if rss/(N-k)>4:flags.append('poor_fit_relative_to_sigma')
        if not multiT:flags.append('thermal_barrier_not_fitted')
        if multiT and np.ptp(T)<10:flags.append('narrow_temperature_range')
        if np.ptp(x)<.02:flags.append('limited_filling_fraction_variation')
        if np.ptp(np.log(a))<.02:flags.append('activity_not_varied')
        v=unpack(p,g);_,_,prediction,c,f=rates(T,e,x,a,v['lambda'],v['w'],v['barrier'],v['scale'],'ICET' if ic else 'ECIT',v['alpha'])
        if not ic and np.any(np.abs(f)*KB*T>=v['lambda']):flags.append('outside_normal_ECIT_formal_eta_range')
        if not ic and multiT and np.any(v['barrier']>=v['lambda']/2):flags.append('ET_limit_energy_separation_questionable')
        if ic:flags.append('ICET_limit_not_verified_beta_unknown')
        aicc=rss+2*k+2*k*(k+1)/(N-k-1)
        rows.append(dict(model=model,k=k,chi2=rss,reduced_chi2=rss/(N-k),AICc=aicc,jac_condition=cond,rank=rank,flags='; '.join(flags) or 'none'))
        for j,n in enumerate(names):
            vv=unpack(p,np.array([j]));get=lambda key:float(np.asarray(vv[key]).reshape(-1)[0]);pars.append(dict(model=model,group=n,lambda_eV=None if ic else get('lambda'),w_ads_eV=get('w'),effective_barrier_eV=get('barrier') if multiT else None,scale_ref_A=get('scale'),alpha=get('alpha') if ic else None))
        out[model+'_I_A']=prediction;out[model+'_coverage']=c;out[model+'_formal_eta_mV']=f*KB*T*1000
    if not rows:raise ValueError('Not enough data')
    rows.sort(key=lambda q:q['AICc']);best=rows[0]['model'];base=rows[0]['AICc']
    for row in rows:row['delta_AICc']=row['AICc']-base
    fig,ax=plt.subplots(figsize=(7.5,4.5));yp=out[best+'_I_A'].to_numpy()
    for j,n in enumerate(names):
        ix=g==j;ax.scatter(y[ix]*1000,yp[ix]*1000,s=20,facecolors='none',edgecolors=f'C{j}',label=n)
    low=min(y.min(),yp.min())*1000;high=max(y.max(),yp.max())*1000;ax.plot([low,high],[low,high],'k--',lw=1);ax.set(xlabel='Observed current (mA)',ylabel='Predicted current (mA)',title='Lowest AICc: '+best);ax.legend();fig.tight_layout()
    return dict(rows=rows,parameters=pars,plots={'Observed vs predicted':core.fig_png(fig)},downloads={'ciet_models.csv':pd.DataFrame(rows).to_csv(index=False),'ciet_parameters.csv':pd.DataFrame(pars).to_csv(index=False),'ciet_predictions.csv':out.to_csv(index=False)},notes='ECIT_barrier varies thermal slope with shared reference current scale (not shared coupling). ECIT_barrier_common_attempt assumes shared unactivated effective scale and different barriers. Conditional limiting-model comparison, not full CIET. ECIT uses Eq.160 with half-erfc scale convention; ICET uses BV limit with effective activation barrier, sqrt(T) prefactor. No independent coupling, beta_red/ox or active area extraction. Known independent Gaussian sigma assumed; AICc does not establish mechanism. Multiple temperatures required to fit thermal barrier. Adsorption assumes equilibrium Langmuir and supplied Li activity. Flagged extrapolation is not valid evidence of reaction limitation.')

def simulate(req):
    T=float(req.get('T_C',25))+273.15;x=float(req.get('theta',.5));a=float(req.get('a_Li',1));l=float(req.get('lambda_eV',.14));w=float(req.get('w_ads_eV',0));b=float(req.get('barrier_eV',.05));s=float(req.get('scale_A',.02));alpha=float(req.get('alpha',.5));limit=float(req.get('eta_limit_mV',150))
    if not np.isfinite([T,x,a,l,w,b,s,alpha,limit]).all() or not (220<=T<=430 and 0<x<1 and a>0 and .03<=l<=2 and -.3<=w<=.3 and 0<=b<=1 and 0<s<=1e3 and .1<=alpha<=.9 and 1<=limit<=500):raise ValueError('Check input ranges')
    e=np.linspace(-limit,limit,201)/1000;data={'eta_mV':e*1000};fig,ax=plt.subplots(figsize=(7.5,4.5));stats=[]
    for m in ('ECIT','ICET'):
        ox,red,i,c,f=rates(T,e,x,a,l,w,b,s,m,alpha);data[m+'_I_A']=i;data[m+'_oxidation_A']=ox;data[m+'_reduction_A']=red;data['formal_eta_mV']=f*KB*T*1000;ax.plot(e*1000,i*1000,label=m);stats.append(dict(model=m,coverage=float(c[0]),I0_A=float(ox[100]),Rct_ohm=float(KB*T/ox[100]),fraction_outside_normal_ECIT=float(np.mean(abs(f)*KB*T>=l)) if m=='ECIT' else None))
    ax.axhline(0,color='grey',lw=.7);ax.axvline(0,color='grey',lw=.7);ax.set(xlabel='Local overpotential (mV)',ylabel='Anodic-positive current (mA)');ax.legend();fig.tight_layout()
    return dict(rows=stats,parameters=[],plots={'Limiting kinetic curves':core.fig_png(fig)},downloads={'ciet_simulation.csv':pd.DataFrame(data).to_csv(index=False)},notes='Same numeric scale/barrier is only illustrative: ECIT and ICET prefactors have different physical meanings. Rct is equilibrium single-interface differential resistance. Neither regime is proven; ECIT extrapolation beyond normal range and ICET at high overpotential are not quantitative predictions.')

def demo():
    rng=np.random.default_rng(7);rows=[]
    for name,b in [('DFOB_demo',.08),('CF3B_demo',.045)]:
        for T in (273.15,298.15,318.15):
            for theta in (.25,.5,.75):
                for a in (.5,1.5):
                    for eta in (-65,-30,30,65):
                        y=float(rates(T,eta/1000,theta,a,.25,-.015,b,.015*np.exp(-(b-.08)/(KB*TREF)))[2]);sd=2e-6
                        rows.append(dict(group=name,T_C=T-273.15,eta_mV=eta,theta=theta,a_Li=a,I_A=y+rng.normal(0,sd),sigma=sd))
    return pd.DataFrame(rows).to_csv(index=False)
