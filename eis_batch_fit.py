"""Exploratory batch EIS fitting: L + Rs + two R||CPE branches (+ optional semi-infinite Warburg).
Input: headerless frequency Hz, Zreal ohm, Zimag ohm. Filename ends _temperature.csv.
Branches are sorted by characteristic time, NOT automatically identified chemically.
"""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def impedance(f,p,warburg=False):
    w=2*np.pi*f
    L,Rs,R1,t1,R2,t2=np.exp(p[:6]); n1,n2=p[6:8]
    z=Rs+1j*w*L+R1/(1+(1j*w*t1)**n1)+R2/(1+(1j*w*t2)**n2)
    if warburg: z=z+np.exp(p[8])/np.sqrt(1j*w)
    return z


def fit_file(path,args):
    raw=pd.read_csv(path,header=None)
    if raw.shape[1]!=3: raise ValueError('Expected exactly three comma-separated columns')
    raw=raw.apply(pd.to_numeric,errors='raise'); f,x,y=raw.to_numpy(float).T
    if not np.all(np.isfinite(raw)) or np.any(f<=0): raise ValueError('Nonfinite data or nonpositive frequency')
    z=x+1j*y
    if args.minus_zimag: z=x-1j*y
    keep=(f>=args.fmin)&(f<=args.fmax)
    f,z=f[keep],z[keep]
    if len(f)<15: raise ValueError('At least 15 retained frequency points required for this exploratory circuit')
    i=np.argsort(f)[::-1]; f,z=f[i],z[i]
    scale=max(np.ptp(z.real),np.median(np.abs(z)),1e-8)
    tau_lo=1/(2*np.pi*f.max()); tau_hi=1/(2*np.pi*f.min())
    L0=max(1e-13,np.max(z.imag[:min(5,len(z))]/(2*np.pi*f[:min(5,len(z))])))
    R0=max(np.min(z.real),scale*0.01,1e-10)
    floor=max(scale*1e-8,1e-12)
    lo=np.r_[np.log([1e-14,floor,floor,tau_lo/100,floor,tau_lo/100]),.35,.35]
    hi=np.r_[np.log([max(1.,L0*1000),scale*1e4,scale*1e4,tau_hi*100,scale*1e4,tau_hi*100]),1.,1.]
    if args.warburg:
        lo=np.r_[lo,np.log(floor*np.sqrt(2*np.pi*f.min()))]; hi=np.r_[hi,np.log(scale*1e4*np.sqrt(2*np.pi*f.max()))]
    weight=np.maximum(np.abs(z),scale*1e-3)
    def residual(p):
        e=(impedance(f,p,args.warburg)-z)/weight
        return np.r_[e.real,e.imag]
    best=None
    for a,b in [(0.12,.50),(.12,.8),(.30,.65),(.30,.9),(.5,.85),(.65,.95)]:
        for frac in [.25,.7]:
            t1,t2=np.exp(np.log(tau_lo)+np.array([a,b])*np.log(tau_hi/tau_lo))
            p=np.r_[np.log([L0,R0,scale*frac,t1,scale*(1-frac),t2]),.85,.85]
            if args.warburg:p=np.r_[p,np.log(scale*.1*np.sqrt(2*np.pi*f.min()))]
            p=np.clip(p,lo+1e-7,hi-1e-7)
            r=least_squares(residual,p,bounds=(lo,hi),x_scale='jac',max_nfev=2000)
            if best is None or r.cost<best.cost: best=r
    p=best.x; L,Rs,R1,t1,R2,t2=np.exp(p[:6]); n1,n2=p[6:8]
    branches=sorted([(t1,R1,n1),(t2,R2,n2)])
    (tf,rf,nf),(ts,rs,ns)=branches
    ff,fs=1/(2*np.pi*tf),1/(2*np.pi*ts)
    sv=np.linalg.svd(best.jac,compute_uv=False); cond=sv[0]/max(sv[-1],1e-300)
    flags=[]
    if not best.success: flags.append('optimizer_failed')
    if ts/tf<10: flags.append('overlapping_relaxations')
    if not (f.min()<fs<f.max() and f.min()<ff<f.max()): flags.append('peak_outside_band')
    if fs<3*f.min() or ff>f.max()/3: flags.append('peak_near_band_edge')
    if cond>1e6: flags.append('ill_conditioned')
    if np.any(best.active_mask): flags.append('parameter_at_bound')
    rmse=np.sqrt(np.mean(np.abs((impedance(f,p,args.warburg)-z)/weight)**2))
    if rmse>.05: flags.append('relative_complex_rmse_gt_5pct')
    match=re.search(r'_(-?\d+(?:\.\d+)?)(?:C)?$',path.stem,re.I)
    if not match: raise ValueError('Filename must end with _temperature.csv e.g. sample_25.csv')
    pred=impedance(f,p,args.warburg)
    pd.DataFrame(dict(Frequency_Hz=f,Zreal=z.real,Zimag=z.imag,Zreal_fit=pred.real,Zimag_fit=pred.imag)).to_csv(args.out/(path.stem+'_fit.csv'),index=False)
    return dict(file=path.name,T_C=float(match.group(1)),n_points=len(f),L_H=L,Rs_ohm=Rs,R_fast_ohm=rf,R_slow_ohm=rs,tau_fast_s=tf,tau_slow_s=ts,peak_fast_Hz=ff,peak_slow_Hz=fs,CPE_Q_fast=tf**nf/rf,CPE_Q_slow=ts**ns/rs,n_fast=nf,n_slow=ns,Warburg_coef=np.exp(p[8]) if args.warburg else np.nan,relative_complex_rmse=rmse,jac_condition=cond,flags=';'.join(flags) or 'none')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True);p.add_argument('--prefix',required=True)
    p.add_argument('--out',type=Path,default=Path('EIS_FIT'));p.add_argument('--fmin',type=float,default=0.);p.add_argument('--fmax',type=float,default=np.inf)
    p.add_argument('--warburg',action='store_true');p.add_argument('--minus-zimag',action='store_true',help='Set only if input third column is -Im(Z)')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    files=sorted(a.folder.glob(a.prefix+'_*.csv'))
    if not files: p.error('No matching files found')
    rows=[]
    for f in files:
        try:
            row=fit_file(f,a); rows.append(row); print(f.name, 'fast=',round(row['R_fast_ohm'],4),'slow=',round(row['R_slow_ohm'],4),'flags=',row['flags'])
        except Exception as ex: print(f'{f.name}: ERROR: {ex}')
    if not rows: raise SystemExit('No successful file processing')
    df=pd.DataFrame(rows).sort_values('T_C'); df.to_csv(a.out/'eis_summary.csv',index=False)
    print('\nSaved:',a.out/'eis_summary.csv')
    print('R_slow is a candidate only; verify assignment, diffusion, residuals, and symmetric-cell factor before MHC. No MHC input is generated automatically.')

if __name__=='__main__': main()
