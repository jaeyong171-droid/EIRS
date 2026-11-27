"""Voltage-curve calibration with held-out independent protocol/cell curves.
Fits log10 multipliers to selected parameters. No real data included.
"""
import copy, io
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import fullcell
ALLOWED={'negative.j0_mAcm3','positive.j0_mAcm3','negative.Ds_cm2s','positive.Ds_cm2s','kappa_mScm','D_bulk_cm2s'}

def read_curve(text,name,role):
    d=pd.read_csv(io.StringIO(text));required=['time_s','voltage_V','current_mAcm2'];a=d[required].to_numpy(float)
    if len(a)<4 or len(a)>5000 or not np.isfinite(a).all() or abs(a[0,0])>1e-9 or np.any(np.diff(a[:,0])<=0) or np.ptp(a[:,2])>1e-8 or abs(a[0,2])<1e-8:raise ValueError(f'{name}: need >=4 increasing points starting t=0, one nonzero constant current, finite values')
    sd=d['sigma_V'].to_numpy(float) if 'sigma_V' in d else np.full(len(d),.005)
    if not np.isfinite(sd).all() or np.any(sd<=0):raise ValueError('sigma_V must be positive')
    return dict(name=name,role=role,time=a[:,0],voltage=a[:,1],current=a[0,2],sigma=sd)

def apply(base,keys,x):
    p=copy.deepcopy(base)
    for k,v in zip(keys,x):
        if '.' in k:
            side,key=k.split('.');p[side][key]*=10**float(v)
        else:p[k]*=10**float(v)
    return p

def predict(base,c):
    p=copy.deepcopy(base);p.update(current_mAcm2=float(c['current']),duration_s=float(c['time'][-1]));s,d,*_=fullcell.solve(p)
    if s['elapsed_s']<c['time'][-1]-1e-6:raise ValueError(f"{c['name']}: simulation stopped before measured end ({s['stop_reason']})")
    return np.interp(c['time'],d.time_s,d.voltage_V)

def calibrate(base,curves,keys,log_bounds=(-.5,.5),max_nfev=25):
    keys=list(keys)
    if not 1<=len(keys)<=3 or len(set(keys))!=len(keys) or not set(keys)<=ALLOWED:raise ValueError('Select 1–3 unique supported parameters')
    base=copy.deepcopy(base);default=fullcell.defaults();base=default|base
    for side in ('negative','positive'):base[side]=default[side]|base[side]
    for key in keys:
        if '.j0_' in key and base[key.split('.')[0]].get('scale_mode','matched')!='matched':raise ValueError('j0 calibration requires matched scale mode')
    if len(curves)>6 or len({c['name'] for c in curves})!=len(curves):raise ValueError('Use up to 6 separately named curves')
    train=[c for c in curves if c['role']=='train'];test=[c for c in curves if c['role']=='holdout'];
    if not train or not test:raise ValueError('Both training and independent holdout curve required')
    if any(np.array_equal(a['time'],b['time']) and np.array_equal(a['voltage'],b['voltage']) and a['current']==b['current'] for a in train for b in test):raise ValueError('Identical training and holdout curve detected')
    if sum(len(c['time']) for c in train)<=len(keys):raise ValueError('Too few training points')
    lo,hi=map(float,log_bounds)
    if not -1<=lo<0<hi<=1:raise ValueError('log bounds must contain zero and stay within [-1,1]')
    failures=0;n=sum(len(c['time']) for c in train)
    def residual(x):
        nonlocal failures
        p=apply(base,keys,x)
        try:return np.concatenate([(predict(p,c)-c['voltage'])/c['sigma'] for c in train])
        except (ValueError,FloatingPointError,OverflowError):failures+=1;return np.full(n,1e4+np.linalg.norm(x))
    x0=np.zeros(len(keys));initial=residual(x0)
    if failures:raise ValueError('Baseline cannot cover training curves; check initial conditions and cutoffs')
    r=least_squares(residual,x0,bounds=(lo,hi),max_nfev=min(50,int(max_nfev)),diff_step=1e-3,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    p=apply(base,keys,r.x);rows=[];frames=[]
    for c in curves:
        try:
            pre=predict(base,c);post=predict(p,c);err=post-c['voltage'];rows.append(dict(curve=c['name'],role=c['role'],current_mAcm2=c['current'],baseline_RMSE_mV=1000*np.sqrt(np.mean((pre-c['voltage'])**2)),RMSE_mV=1000*np.sqrt(np.mean(err**2)),MAE_mV=1000*np.mean(abs(err)),bias_mV=1000*np.mean(err),status='ok'))
            frames.append(pd.DataFrame(dict(curve=c['name'],role=c['role'],time_s=c['time'],measured_V=c['voltage'],baseline_V=pre,predicted_V=post,residual_mV=1000*err)))
        except ValueError as e:rows.append(dict(curve=c['name'],role=c['role'],current_mAcm2=c['current'],status=str(e)))
    sv=np.linalg.svd(r.jac,compute_uv=False);cond=float(sv[0]/sv[-1]) if sv[-1]>1e-12 else float('inf');bound=bool(np.any(np.minimum(r.x-lo,hi-r.x)<.005));warn=[]
    if cond>1e3 or sv[-1]<1:warn.append('Weak local sensitivity / parameter identifiability; do not interpret fitted values as intrinsic properties.')
    if bound:warn.append('At least one multiplier near search bound.')
    if not r.success:warn.append('Optimizer stopped without convergence.')
    if failures:warn.append(f'{failures} invalid simulations rejected during optimization.')
    if any(z['status']!='ok' for z in rows):warn.append('At least one protocol cannot be predicted over the observed time range.')
    return dict(parameters=pd.DataFrame(dict(parameter=keys,multiplier=10**r.x,log10_multiplier=r.x)),metrics=pd.DataFrame(rows),curves=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(),config=p,diagnostics=dict(success=bool(r.success),nfev=r.nfev,jacobian_condition=cond,jacobian_singular_values=sv.tolist(),at_bound=bound,invalid_evaluations=failures),warnings=warn)

def demo():
    base=fullcell.defaults();base.update(duration_s=120,dt_s=10,nx=6,nr=6,ns=3);truth=apply(base,['positive.j0_mAcm3'],[np.log10(1.5)]);rng=np.random.default_rng(20);curves=[]
    for name,role,J in [('synthetic_train_1','train',1),('synthetic_holdout_2','holdout',2)]:
        _,d,*_=fullcell.solve(truth|dict(current_mAcm2=J));d=d.assign(current_mAcm2=J,sigma_V=.0002);d['voltage_V']+=rng.normal(0,.0002,len(d));curves.append(read_curve(d.to_csv(index=False),name,role))
    return base,curves
