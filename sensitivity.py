"""Global variance-based sensitivity, v0.15. Independent inputs, scrambled Sobol
pick-freeze A/B/AB_i, Jansen first and total estimators. No imputation of failures.
All example ranges are hypothetical; not a validated electrolyte design rule.
"""
import argparse, copy, json, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import qmc
import fullcell

ALLOWED={'kappa_mScm','D_bulk_cm2s','tplus','chi','c0_M','separator_tortuosity','separator_um'}|{f'{s}.{k}' for s in ['positive','negative'] for k in ['j0_mAcm3','Ds_cm2s','thickness_um','tortuosity','porosity','sigma_Scm','radius_um','capacity_mAhcm3','lambda_eV','w_ads_eV','barrier_eV','scale_Acm3']}
METRICS={'capacity_mAhcm2':'Transferred capacity up to cutoff or time limit','completed':'Reached requested duration (binary)','loss_horizon_mV':'Polarization relative to OCP at mean stoichiometry, fixed horizon','salt_min_horizon_M':'Minimum electrolyte concentration at fixed horizon','positive_cv_horizon':'Positive electrode final reaction CV at fixed horizon','negative_cv_horizon':'Negative electrode final reaction CV at fixed horizon','loss_30s_mV':'Polarization relative to mean-state OCP at 30 s (interpolated)'}

def demo(scenario='horizon'):
    p=fullcell.defaults();p.update(current_mAcm2=-1.5,duration_s=120,dt_s=10,nx=6,nr=6,ns=3,V_min=3.3,V_max=4.25)
    for s in ['negative','positive']:p[s].update(model='BV',scale_mode='matched')
    if scenario=='cutoff':p.update(current_mAcm2=-2,V_min=3.52)
    elif scenario!='horizon':raise ValueError('Unknown demo')
    f=[('kappa_mScm',5,15,'loguniform'),('D_bulk_cm2s',1e-6,5e-6,'loguniform'),('tplus',.25,.55,'uniform'),('positive.j0_mAcm3',75,250,'loguniform'),('negative.j0_mAcm3',120,350,'loguniform'),('positive.thickness_um',50,100,'uniform'),('positive.tortuosity',2,4,'uniform')]
    return p,[dict(name=k,low=a,high=b,distribution=t) for k,a,b,t in f]

def put(p,k,v):
    if '.' in k:s,k=k.split('.');p.setdefault(s,{})[k]=float(v)
    else:p[k]=float(v)

def validate(p,f):
    base=fullcell.config(p)
    if not 2<=len(f)<=12:raise ValueError('Choose 2–12 independent factors')
    seen=set()
    if abs(base['current_mAcm2'])<1e-9:raise ValueError('Use nonzero applied current')
    for a in f:
        k=a['name'];lo,hi=float(a['low']),float(a['high']);dist=a['distribution']
        if k not in ALLOWED or k in seen or not np.isfinite([lo,hi]).all() or lo>=hi or dist not in ['uniform','loguniform'] or (dist=='loguniform' and lo<=0):raise ValueError('Invalid or repeated factor: '+str(a))
        seen.add(k)
        if '.' in k:
            side,field=k.split('.');e=base[side];model=e['model']
            if field=='lambda_eV' and model!='ECIT':raise ValueError(k+' inactive unless ECIT')
            if field in ('w_ads_eV','barrier_eV','scale_Acm3') and model not in ('ECIT','ICET'):raise ValueError(k+' inactive in selected law')
            if field in ('barrier_eV','scale_Acm3') and e['scale_mode']!='reference':raise ValueError(k+' cancels or is inactive under matched j0')
            if field=='j0_mAcm3' and model in ('ECIT','ICET') and e['scale_mode']=='reference':raise ValueError(k+' inactive in reference mode')
        for v in (lo,hi):
            c=copy.deepcopy(p);put(c,k,v);fullcell.config(c)
    return base

def matrices(d,m,seed):
    u=qmc.Sobol(d=2*d,scramble=True,seed=int(seed)).random_base2(m);a,b=u[:,:d],u[:,d:];ab=np.repeat(a[None,:,:],d,axis=0)
    for i in range(d):ab[i,:,i]=b[:,i]
    return np.concatenate([a[None],b[None],ab],axis=0)

def transform(u,f):
    x=np.empty_like(u)
    for i,a in enumerate(f):
        lo,hi=float(a['low']),float(a['high']);x[...,i]=lo+(hi-lo)*u[...,i] if a['distribution']=='uniform' else np.exp(np.log(lo)+(np.log(hi)-np.log(lo))*u[...,i])
    return x

def indices(y):
    """y shape (d+2,N); preserve negative finite-sample estimates."""
    y=np.asarray(y,float)
    if y.ndim!=2 or y.shape[0]<4 or not np.isfinite(y).all():return None,'missing_or_invalid_response'
    a,b=y[:2];ab=y[2:];var=np.var(np.r_[a,b]);tol=(1e-12*max(1,np.max(np.abs(y))))**2
    if var<=tol:return None,'constant_or_negligible_variance'
    return (1-np.mean((b-ab)**2,axis=1)/(2*var),np.mean((a-ab)**2,axis=1)/(2*var)),'ok'

def mean_ocv(e,theta):
    table=e['ocp_table'];return float(np.interp(theta,table[:,0],table[:,1])) if table is not None else e['U_ref_V']+e['U_slope_V']*(theta-e['theta'])

def evaluate(p):
    out={k:np.nan for k in METRICS};out.update(status='failed',stop='',warnings='',warning_count=0,elapsed_s=np.nan)
    try:
        cfg=fullcell.config(p);s,h,profile,_,w=fullcell.solve(p);stop=s['stop_reason'];elapsed=s['elapsed_s'];out.update(stop=stop,elapsed_s=elapsed,warnings='; '.join(w),warning_count=len(w))
        direction=np.sign(cfg['current_mAcm2']);cut=(direction>0 and stop=='upper voltage cutoff') or (direction<0 and stop=='lower voltage cutoff') or (stop=='initial voltage outside cutoff' and ((direction>0 and s['final_voltage_V']>=cfg['V_max']) or (direction<0 and s['final_voltage_V']<=cfg['V_min'])))
        complete=stop=='duration reached' and abs(elapsed-cfg['duration_s'])<1e-7
        if any('outside normal-regime' in z for z in w):out['status']='kinetic_screen_failed';return out
        if not (complete or cut):return out
        out.update(status='duration' if complete else 'cutoff',capacity_mAhcm2=s['capacity_mAhcm2'],completed=float(complete))
        ocv=np.array([mean_ocv(cfg['positive'],a)-mean_ocv(cfg['negative'],b) for a,b in zip(h.theta_positive,h.theta_negative)]);loss=direction*(h.voltage_V.to_numpy()-ocv)*1000
        if elapsed>=30:out['loss_30s_mV']=float(np.interp(30,h.time_s,loss))
        if complete:
            out.update(loss_horizon_mV=float(loss[-1]),salt_min_horizon_M=float(h.min_salt_M.iloc[-1]))
            for side in ['positive','negative']:
                a=profile.loc[profile.region==side,'reaction_mAcm3'].to_numpy();out[side+'_cv_horizon']=float(np.std(a)/abs(np.mean(a)))
        return out
    except Exception as e:out['stop']=type(e).__name__+': '+str(e);return out

def analyze(p,f,m=5,reps=3,seed=20261127,progress=None):
    validate(p,f);m=int(m);reps=int(reps);seed=int(seed);d=len(f);n=2**m
    if not 3<=m<=10 or not 2<=reps<=8 or reps*n*(d+2)>50000:raise ValueError('Use power 3–10, 2–8 scrambles, at most 50000 evaluations')
    rows=[];blocks=[];t=time.monotonic();total=reps*n*(d+2)
    for r in range(reps):
        x=transform(matrices(d,m,seed+r),f);block={k:np.full((d+2,n),np.nan) for k in METRICS}
        for j in range(d+2):
            for i in range(n):
                values=x[j,i];cfg=copy.deepcopy(p)
                for a,v in zip(f,values):put(cfg,a['name'],v)
                result=evaluate(cfg);rows.append(dict(replicate=r,block='A' if j==0 else 'B' if j==1 else 'AB_'+f[j-2]['name'],sample=i,**dict(zip([a['name'] for a in f],values)),**result))
                for k in METRICS:block[k][j,i]=result[k]
                if progress and (len(rows)%16==0 or len(rows)==total):progress(len(rows),total)
        blocks.append(block)
    samples=pd.DataFrame(rows);records=[];status=[];per=[]
    for metric in METRICS:
        vals=[b[metric] for b in blocks];missing=sum(int((~np.isfinite(v)).sum()) for v in vals)
        results=[indices(v) for v in vals]
        if missing or any(x[0] is None for x in results):status.append(dict(metric=metric,status='withheld_missing' if missing else 'withheld_constant_or_degenerate',missing=missing,total=total));continue
        arr=np.array([x[0] for x in results]);half=[indices(v[:,:n//2])[0] for v in vals];half_ok=all(z is not None for z in half);halfarr=np.array(half) if half_ok else None
        status.append(dict(metric=metric,status='screening_only',missing=0,total=total))
        for i,a in enumerate(f):
            s,st=arr[:,0,i],arr[:,1,i];gap=st-s
            records.append(dict(metric=metric,factor=a['name'],S1_mean=s.mean(),ST_mean=st.mean(),interaction_gap_mean=gap.mean(),S1_scramble_sd=s.std(ddof=1),ST_scramble_sd=st.std(ddof=1),ST_min=st.min(),ST_max=st.max(),ST_half_mean=float(halfarr[:,1,i].mean()) if half_ok else np.nan,ST_half_delta=float(st.mean()-halfarr[:,1,i].mean()) if half_ok else np.nan))
            for r in range(reps):per.append(dict(metric=metric,factor=a['name'],replicate=r,S1=s[r],ST=st[r]))
    base=samples[samples.block.isin(['A','B'])];counts=base.status.value_counts().to_dict();summary=dict(evaluations=total,N=n,replicates=reps,seed=seed,elapsed_wall_s=time.monotonic()-t,base_sample_count=len(base),base_status_counts={str(k):int(v) for k,v in counts.items()},base_warning_count=int((base.warning_count>0).sum()),all_status_counts={str(k):int(v) for k,v in samples.status.value_counts().items()},note='Independent hypothetical priors, not causal or experimentally calibrated. Scramble SD is not a confidence interval. ST-S1 includes all interactions, not specific pair effects.')
    return dict(samples=samples,indices=pd.DataFrame(records,columns=['metric','factor','S1_mean','ST_mean','interaction_gap_mean','S1_scramble_sd','ST_scramble_sd','ST_min','ST_max','ST_half_mean','ST_half_delta']),replicates=pd.DataFrame(per),status=pd.DataFrame(status),summary=summary,config=p,factors=f)

def self_test():
    # Independent analytic functions; independent scrambles and nested base-2 design.
    rows=[]
    for name,d,truth1,trutht in [('additive',3,np.array([1,4,9])/14,np.array([1,4,9])/14),('ishigami',3,np.array([.313905,.442411,0]),np.array([.557589,.442411,.243684]))]:
        results=[]
        for seed in [13,51,91,137]:
            u=matrices(d,12,seed);x,y,z=np.moveaxis(u,-1,0)
            if name=='additive':v=x+2*y+3*z
            else:x,y,z=(x*2*np.pi-np.pi,y*2*np.pi-np.pi,z*2*np.pi-np.pi);v=np.sin(x)+7*np.sin(y)**2+.1*z**4*np.sin(x)
            results.append(indices(v)[0])
        a=np.mean(results,axis=0)
        for label,est,truth in [('S1',a[0],truth1),('ST',a[1],trutht)]:
            err=float(np.max(abs(est-truth)));rows.append(dict(test=name+'_'+label,error=err,tolerance=.025,status='pass' if err<.025 else 'fail'))
    u=matrices(3,4,1);y=np.ones(u.shape[:2]);rows.append(dict(test='constant_withheld',error=0,tolerance=0,status='pass' if indices(y)[0] is None else 'fail'));y[0,0]=np.nan;rows.append(dict(test='missing_withheld',error=0,tolerance=0,status='pass' if indices(y)[0] is None else 'fail'))
    p,f=demo();r=evaluate(p);rows.append(dict(test='fullcell_duration',error=0,tolerance=0,status='pass' if r['status']=='duration' and np.isfinite(r['loss_horizon_mV']) else 'fail'))
    p['V_min']=3.69;r=evaluate(p);rows.append(dict(test='cutoff_not_failure',error=0,tolerance=0,status='pass' if r['status']=='cutoff' and r['capacity_mAhcm2']==0 and np.isnan(r['loss_horizon_mV']) else 'fail'))
    return pd.DataFrame(rows)

def save(r,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for k in ('samples','indices','replicates','status'):r[k].to_csv(out/(k+'.csv'),index=False)
    for k in ('summary','config','factors'):(out/(k+'.json')).write_text(json.dumps(r[k],indent=2),encoding='utf8')
    (out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__),indent=2),encoding='utf8')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scenario',choices=['horizon','cutoff'],default='horizon');a.add_argument('--config');a.add_argument('--factors');a.add_argument('--power',type=int,default=5);a.add_argument('--replicates',type=int,default=3);a.add_argument('--seed',type=int,default=20261127);a.add_argument('--out',default='results/sensitivity');a.add_argument('--test-only',action='store_true');args=a.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);tests=self_test();tests.to_csv(out/'checks.csv',index=False);print(tests.to_string(index=False),flush=True)
    if not (tests.status=='pass').all():raise SystemExit(1)
    if not args.test_only:
        p,f=demo(args.scenario)
        if args.config:p=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
        if args.factors:f=json.loads(Path(args.factors).read_text(encoding='utf-8-sig'))
        r=analyze(p,f,args.power,args.replicates,args.seed,lambda a,b:print(f'{a}/{b}',flush=True) if a%128==0 or a==b else None);save(r,out);print(r['summary']);print(r['status'].to_string(index=False));print(r['indices'].to_string(index=False))
