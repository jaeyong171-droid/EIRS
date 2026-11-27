"""One-rail finite TLM for identical symmetric cells; headerless f, ReZ, ImZ CSV. Rion, Ri, Ra: single electrode; Rs,L: cell. Ri is NOT confirmed intrinsic Rct."""
import argparse, re, zipfile, io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
MODELS=('simple','external','distributed')
def tlm(Rion,Zs):
    # Stable evaluation of g*coth(g), with principal square root.
    Zs = np.asarray(Zs, dtype=complex)
    g = np.sqrt(Rion / Zs)
    factor = np.empty_like(g)
    small = np.abs(g) < 1e-4
    large = g.real > 20.0
    middle = ~(small | large)
    x = g[small]
    factor[small] = 1 + x*x/3 - x**4/45
    factor[large] = g[large]  # coth(g) -> 1
    x = g[middle]
    factor[middle] = x / np.tanh(x)
    return Zs * factor
def impedance(f,p,model):
    jw=2j*np.pi*f
    L,Rs,Rion,Ri,tau,W=np.exp(p[:6]); n=p[6]
    Zi=1/((jw*tau)**n/Ri+1/(Ri+W/np.sqrt(jw)))
    extra=0
    if model!='simple':
        Ra,ta=np.exp(p[7:9]); na=p[9]; arc=Ra/(1+(jw*ta)**na)
        if model=='distributed': Zi=Zi+arc
        else: extra=arc
    return Rs+jw*L+2*(tlm(Rion,Zi)+extra)
def fit(f,z,model,starts=7):
    scale=max(np.ptp(z.real),np.median(abs(z)),1e-6); w=2*np.pi*f
    L0=max(1e-12,np.max(z.imag[:5]/w[:5])); Rs0=max(np.min(z.real),scale*.01)
    tlo=1/(2*np.pi*max(f)); thi=1/(2*np.pi*min(f)); floor=scale*1e-7
    lo=np.r_[np.log([1e-14,floor,floor,floor,tlo/100,floor*np.sqrt(w.min())]),.35]
    hi=np.r_[np.log([1e-3,scale*1e3,scale*1e3,scale*1e3,thi*100,scale*1e3*np.sqrt(w.max())]),1.]
    if model!='simple':
        lo=np.r_[lo,np.log([floor,tlo/100]),.35]; hi=np.r_[hi,np.log([scale*1e3,thi*100]),1.]
    weight=np.maximum(abs(z),scale*1e-3)
    def residual(p):
        e=(impedance(f,p,model)-z)/weight; return np.r_[e.real,e.imag]
    rng=np.random.default_rng(42); results=[]
    for i in range(starts):
        rp=scale*[.02,.2,1][i%3] if i<3 else scale*10**rng.uniform(-2,1)
        ti=10**rng.uniform(np.log10(tlo)+1,np.log10(thi)-1)
        p=np.r_[np.log([L0,Rs0,rp,scale*.25,ti,scale*.1*np.sqrt(w.min())]),.8]
        if model!='simple': p=np.r_[p,np.log([scale*.1,10**rng.uniform(np.log10(tlo),np.log10(thi)-1)]),.85]
        res=least_squares(residual,np.clip(p,lo+1e-8,hi-1e-8),bounds=(lo,hi),x_scale='jac',max_nfev=600)
        results.append(res)
    best=min(results,key=lambda r:r.cost); p=best.x; pred=impedance(f,p,model); rss=2*best.cost; N=2*len(f); k=len(p)
    sv=np.linalg.svd(best.jac,compute_uv=False); cond=sv[0]/max(sv[-1],1e-300)
    L,Rs,Rion,Ri,tau,W=np.exp(p[:6]); n=p[6]
    close=[r for r in results if r.cost<=best.cost*1.01+1e-12]; rps=np.exp([r.x[2] for r in close]); ris=np.exp([r.x[3] for r in close]); flags=[]
    if not best.success: flags.append('optimizer_failed')
    if np.any(np.minimum(p-lo,hi-p)<1e-4): flags.append('at_bound')
    if cond>1e5: flags.append('ill_conditioned')
    if rps.max()/rps.min()>2: flags.append('Rion_multistart_spread')
    if ris.max()/ris.min()>2: flags.append('Ri_multistart_spread')
    if not min(f)*3<1/(2*np.pi*tau)<max(f)/3: flags.append('local_Ri_CPE_frequency_near_or_outside_band')
    if np.sqrt(rss/len(f))>.05: flags.append('rmse_gt_5pct')
    aicc=N*np.log(max(rss/N,1e-300))+2*k+2*k*(k+1)/(N-k-1)
    row=dict(model=model,n_points=len(f),k=k,L_H=L,Rs_cell_ohm=Rs,Rion_single_ohm=Rion,Ri_single_ohm=Ri,tau_i_s=tau,n_i=n,Q_i=tau**n/Ri,W_single=W,Rarc_single_ohm=np.exp(p[7]) if model!='simple' else 0,tau_arc_s=np.exp(p[8]) if model!='simple' else np.nan,n_arc=p[9] if model!='simple' else np.nan,rmse=np.sqrt(rss/len(f)),AICc=aicc,jac_condition=cond,near_optima=len(close),Rion_near_min=rps.min(),Rion_near_max=rps.max(),Ri_near_min=ris.min(),Ri_near_max=ris.max(),flags=';'.join(flags) or 'none')
    return row,pred

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--folder',type=Path); ap.add_argument('--zip',type=Path); ap.add_argument('--prefix',default=''); ap.add_argument('--out',type=Path,default=Path('TLM_FIT')); ap.add_argument('--fmax',type=float,nargs='+',default=[1e6,1e5]); ap.add_argument('--starts',type=int,default=7); a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    sources=[]
    if a.zip:
        with zipfile.ZipFile(a.zip) as zz:
            for name in zz.namelist():
                s=name.replace('\\','/'); base=s.split('/')[-1]
                if s.startswith('EIS_DATA/') and base.lower().endswith('.csv') and base.lower().startswith(a.prefix.lower()): sources.append((base,zz.read(name)))
    elif a.folder: sources=[(p.name,p.read_bytes()) for p in a.folder.glob('*.csv') if p.name.lower().startswith(a.prefix.lower())]
    else: ap.error('--folder or --zip required')
    if not sources: ap.error('no matching files')
    rows=[]; predictions=[]
    for name,b in sorted(sources):
        m=re.search(r'_(Anode|Cathode)_(-?\d+(?:\.\d+)?)\.csv$',name,re.I)
        if not m: print('skip',name); continue
        d=pd.read_csv(io.BytesIO(b),header=None).apply(pd.to_numeric,errors='raise').to_numpy(float)
        if d.shape[1]!=3 or not np.isfinite(d).all() or np.any(d[:,0]<=0): raise ValueError('Invalid EIS CSV: '+name)
        f,z=d[:,0],d[:,1]+1j*d[:,2]; order=np.argsort(f)[::-1]; f,z=f[order],z[order]
        for fmax in a.fmax:
            keep=f<=fmax; F,Z=f[keep],z[keep]
            if len(F)<15: raise ValueError('Insufficient data')
            for model in MODELS:
                row,pred=fit(F,Z,model,starts=a.starts); meta=dict(file=name,electrode=m[1].capitalize(),composition=name[:m.start()],T_C=float(m[2]),fmax=fmax)
                rows.append(dict(**meta,**row)); predictions.append(pd.DataFrame(dict(**meta,model=model,f_Hz=F,Zreal=Z.real,Zimag=Z.imag,Zreal_fit=pred.real,Zimag_fit=pred.imag)))
            print(name,fmax,[(r['model'],round(r['rmse']*100,2),round(r['Rion_single_ohm'],3),round(r['Ri_single_ohm'],3),r['flags']) for r in rows[-3:]],flush=True)
        pd.DataFrame(rows).to_csv(a.out/'tlm_summary.csv',index=False); pd.concat(predictions,ignore_index=True).to_csv(a.out/'tlm_predictions.csv',index=False)
if __name__=='__main__': main()
