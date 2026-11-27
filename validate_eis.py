"""Complex Lin-KK screening and nonnegative DRT with explicit series Warburg sensitivity."""
import argparse, zipfile, io
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import nnls
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def stack(a): return np.r_[a.real,a.imag]
def matrix(a,z): return np.vstack([a.real/abs(z)[:,None],a.imag/abs(z)[:,None]])
def kk(f,z):
    w=2*np.pi*f; b=stack(z/abs(z)); out=[]
    for m in range(3,51):
        tau=np.geomspace(1/w.max(),1/w.min(),m)
        a=np.column_stack([np.ones(len(f)),1j*w/w.max(),1/(1j*w/w.min()),1/(1+1j*w[:,None]*tau)])
        x=np.linalg.lstsq(matrix(a,z),b,rcond=None)[0]; r=x[3:]; mu=1-np.abs(r[r<0]).sum()/max(r[r>=0].sum(),1e-30)
        out.append((m,mu,a@x))
        if mu<=.85: break
    return out[-1],out

def drt(f,z,alpha,warburg):
    w=2*np.pi*f; tau=np.geomspace(1/w.max()/10,1/w.min()*10,101); step=np.log(tau[1]/tau[0]); scale=np.median(abs(z))
    a=np.column_stack([np.ones(len(f)),1j*w/w.max(),*( [1/np.sqrt(1j*w/w.min())] if warburg else []),1/(1+1j*w[:,None]*tau)])*scale
    p=a.shape[1]-len(tau); A=matrix(a,z); b=stack(z/abs(z)); D=np.zeros((len(tau)-2,a.shape[1])); D[:,p:]=np.diff(np.eye(len(tau)),n=2,axis=0)
    x,_=nnls(np.vstack([A,np.sqrt(alpha)*D]),np.r_[b,np.zeros(len(D))],maxiter=3000)
    return tau,x[p:]*scale/step,a@x

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--zip',type=Path); ap.add_argument('--folder',type=Path); ap.add_argument('--out',type=Path,default=Path('EIS_VALIDATION')); args=ap.parse_args(); o=args.out;o.mkdir(parents=True,exist_ok=True)
    if args.zip:
        with zipfile.ZipFile(args.zip) as zz: sources=[(n.replace('\\','/').split('/')[-1],zz.read(n)) for n in zz.namelist() if n.replace('\\','/').startswith('EIS_DATA/') and n.lower().endswith('.csv')]
    else: sources=[(p.name,p.read_bytes()) for p in args.folder.glob('*.csv')]
    ks=[]; kres=[]; ds=[]; peaks=[]; dr=[]
    for name,raw in sorted(sources):
        d=pd.read_csv(io.BytesIO(raw),header=None).to_numpy(float); f=d[:,0];z=d[:,1]+1j*d[:,2]; ix=np.argsort(f)[::-1];f=f[ix];z=z[ix]
        for top in [1e6,1e5]:
            ff=f[f<=top]; zz=z[f<=top]; (m,mu,zh),_=kk(ff,zz); e=(zh-zz)/abs(zz); mid=ff<=1e4
            ks.append(dict(file=name,fmax=top,M=m,mu=mu,rmse_pct=100*np.sqrt(np.mean(abs(e)**2)),max_pct=100*max(abs(e)),mid_low_rmse_pct=100*np.sqrt(np.mean(abs(e[mid])**2)),max_error_Hz=ff[np.argmax(abs(e))]))
            kres.extend(dict(file=name,fmax=top,f_Hz=fi,real_resid_pct=er.real*100,imag_resid_pct=er.imag*100) for fi,er in zip(ff,e))
            for w in [False,True]:
                for alpha in [.001,.01,.1]:
                    tau,g,zh=drt(ff,zz,alpha,w); er=(zh-zz)/abs(zz); ids,_=find_peaks(g,prominence=max(g)*.035)
                    ds.append(dict(file=name,fmax=top,warburg=w,alpha=alpha,rmse_pct=100*np.sqrt(np.mean(abs(er)**2)),n_peaks=len(ids)))
                    for i in ids: peaks.append(dict(file=name,fmax=top,warburg=w,alpha=alpha,tau_s=tau[i],peak_Hz=1/(2*np.pi*tau[i]),gamma_ohm=g[i],inside_band=ff.min()<=1/(2*np.pi*tau[i])<=ff.max()))
                    dr.extend(dict(file=name,fmax=top,warburg=w,alpha=alpha,tau_s=t,gamma_ohm=v) for t,v in zip(tau,g))
    for name,rows in [('kk_summary',ks),('kk_residuals',kres),('drt_summary',ds),('drt_peaks',peaks),('drt_curves',dr)]:pd.DataFrame(rows).to_csv(o/(name+'.csv'),index=False)
    D=pd.DataFrame(dr); K=pd.DataFrame(kres)
    for el in ['Cathode','Anode']:
        fig,ax=plt.subplots(figsize=(8,4.6))
        for n in sorted(D.file.unique()):
            if not n.lower().endswith(el.lower()+'_25.csv'):continue
            q=D[(D.file==n)&(D.fmax==1e6)&D.warburg&(D.alpha==.01)]; ax.semilogx(q.tau_s,q.gamma_ohm,label=n.split('_')[0]);
        ax.set(xlabel='Relaxation time (s)',ylabel='gamma (ohm per ln tau)',title=el+' — DRT, 25 °C (series W)');ax.axvspan(1e-8,1/(2*np.pi*1e6),alpha=.08,color='gray');ax.axvspan(1/(2*np.pi*.1),20,alpha=.08,color='gray');ax.legend();fig.tight_layout();fig.savefig(o/(el+'_drt.png'),dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4.6))
        for n in sorted(K.file.unique()):
            if not n.lower().endswith(el.lower()+'_25.csv'):continue
            q=K[(K.file==n)&(K.fmax==1e6)];ax.semilogx(q.f_Hz,np.hypot(q.real_resid_pct,q.imag_resid_pct),label=n.split('_')[0]);
        ax.set(xlabel='Frequency (Hz)',ylabel='Complex relative residual (%)',title=el+' — Lin-KK screening, 25 °C');ax.legend();fig.tight_layout();fig.savefig(o/(el+'_kk.png'),dpi=180);plt.close(fig)
if __name__=='__main__':main()
