"""Research Studio numerical adapters. Exploratory; physical assignments require independent validation."""
import io, tempfile, base64, math, re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import eis_batch_fit as eec
import tlm_batch_fit as tm
import validate_eis as val
from mhc_ciet_starter import KB, current_and_g


def parse_eis(text, minus=False, fmin=0, fmax=2e6):
    rows=[]; skipped=0
    for line in text.lstrip('\ufeff').splitlines():
        if not line.strip(): continue
        parts=line.strip().replace(',', ' ').replace(';',' ').split()
        try: row=[float(x) for x in parts[:3]]
        except ValueError:
            if not rows and skipped==0: skipped+=1; continue
            raise ValueError('Unexpected nonnumeric EIS row: '+line[:70])
        if len(parts)!=3 or len(row)!=3: raise ValueError('EIS requires exactly 3 columns: f, ReZ, ImZ.')
        rows.append(row)
    d=np.array(rows,float)
    if d.ndim!=2 or d.shape[1]!=3 or not np.isfinite(d).all() or np.any(d[:,0]<=0): raise ValueError('Invalid EIS data')
    d=d[(d[:,0]>=fmin)&(d[:,0]<=fmax)]; d=d[np.argsort(d[:,0])[::-1]]
    if len(d)<15 or len(np.unique(d[:,0]))<15: raise ValueError('Need at least 15 unique frequencies in selected band')
    if len(np.unique(d[:,0]))!=len(d): raise ValueError('Duplicate frequencies: separate repeated sweeps first.')
    f=d[:,0]; z=d[:,1]+(-1j if minus else 1j)*d[:,2]
    if np.any(abs(z)==0): raise ValueError('Zero impedance cannot be modulus weighted.')
    return f,z

def metrics(z,pred,k):
    e=(pred-z)/abs(z); rss=float(np.sum(abs(e)**2)); N=2*len(z)
    return {'relative_RMSE_pct':100*np.sqrt(rss/len(z)), 'AICc':N*np.log(max(rss/N,1e-300))+2*k+2*k*(k+1)/(N-k-1)}

def fit_tlm(f,z,model,starts=7,limit=None,blocking=False,arc=True):
    """Same nonblocking topology as original; constrain single-electrode Rion. Blocking adds optional cell HF arc."""
    s=max(np.ptp(z.real),np.median(abs(z)),1e-6); w=2*np.pi*f; jw=1j*w; tlo=1/w.max(); thi=1/w.min(); floor=s*1e-7
    if not blocking:
        lo=np.r_[np.log([1e-14,floor,floor,floor,tlo/100,floor*np.sqrt(w.min())]),.35]
        hi=np.r_[np.log([1e-3,s*1e3,s*1e3,s*1e3,thi*100,s*1e3*np.sqrt(w.max())]),1.]
        if model!='simple': lo=np.r_[lo,np.log([floor,tlo/100]),.35]; hi=np.r_[hi,np.log([s*1e3,thi*100]),1.]
        def predict(p): return tm.impedance(f,p,model)
        idx=2
    else:
        # Rs, Rion(single), Q(single), n; optional HF R,tau,n (cell); optional L not used.
        lo=np.r_[np.log([floor,floor,1e-12]),.35]; hi=np.r_[np.log([s*1e3,s*1e4,1e4]),1.]
        if arc: lo=np.r_[lo,np.log([floor,tlo/100]),.35]; hi=np.r_[hi,np.log([s*1e3,thi*100]),1.]
        def predict(p):
            rs,rion,q=np.exp(p[:3]); n=p[3]; v=rs+2*tm.tlm(rion,1/(q*jw**n))
            if arc: v=v+np.exp(p[4])/(1+(jw*np.exp(p[5]))**p[6])
            return v
        idx=1
    if limit:
        a,b=map(float,limit)
        if not 0<a<b: raise ValueError('Rion range requires 0 < lower < upper.')
        lo[idx],hi[idx]=np.log([a,b])
    rng=np.random.default_rng(42); fits=[]
    for i in range(starts):
        if blocking:
            p=np.r_[np.log([max(min(z.real)*.8,floor),s*10**rng.uniform(-.3,1), 1/(s*w.min()**.8)]),.85]
            if arc:p=np.r_[p,np.log([s*.3,10**rng.uniform(np.log10(tlo),np.log10(thi))]),.85]
        else:
            p=np.r_[np.log([max(1e-12,np.max(z.imag[:5]/w[:5])),max(min(z.real),floor),s*10**rng.uniform(-2,1),s*.25,10**rng.uniform(np.log10(tlo),np.log10(thi)),s*.1*np.sqrt(w.min())]),.8]
            if model!='simple':p=np.r_[p,np.log([s*.1,10**rng.uniform(np.log10(tlo),np.log10(thi))]),.85]
        def res(p):
            v=(predict(p)-z)/abs(z);return np.r_[v.real,v.imag]
        r=least_squares(res,np.clip(p,lo+1e-8,hi-1e-8),bounds=(lo,hi),x_scale='jac',max_nfev=1000); fits.append(r)
    r=min(fits,key=lambda x:x.cost); p=r.x; pred=predict(p); sv=np.linalg.svd(r.jac,compute_uv=False); cond=sv[0]/max(sv[-1],1e-300)
    close=[x for x in fits if x.cost<=r.cost*1.01+1e-12]; rr=np.exp([x.x[idx] for x in close]); flags=[]
    if not r.success:flags.append('optimizer_failed')
    if np.any(np.minimum(p-lo,hi-p)<1e-4):flags.append('parameter_at_bound')
    if cond>1e5:flags.append('ill_conditioned')
    if rr.max()/rr.min()>2:flags.append('Rion_multistart_spread')
    out=dict(Rion_single_ohm=np.exp(p[idx]),jac_condition=cond,Rion_near_min=rr.min(),Rion_near_max=rr.max(),flags=';'.join(flags) or 'none',**metrics(z,pred,len(p)))
    if blocking:
        out.update(Rs_cell_ohm=np.exp(p[0]),Q_single=np.exp(p[2]),n=p[3],RHF_cell_ohm=np.exp(p[4]) if arc else 0)
        if arc:out.update(tau_HF_s=np.exp(p[5]),n_HF=p[6])
    else:
        out.update(L_H=np.exp(p[0]),Rs_cell_ohm=np.exp(p[1]),Ri_single_ohm=np.exp(p[3]),tau_i_s=np.exp(p[4]),W_single=np.exp(p[5]),n_i=p[6])
        if model!='simple':out.update(Rarc_single_ohm=np.exp(p[7]),tau_arc_s=np.exp(p[8]),n_arc=p[9])
    return out,pred

def fig_png(fig):
    buf=io.BytesIO();fig.tight_layout();fig.savefig(buf,format='png',dpi=135,bbox_inches='tight');plt.close(fig);return base64.b64encode(buf.getvalue()).decode()

def csv(d):return pd.DataFrame(d).to_csv(index=False)

def eis_analysis(req):
    f,z=parse_eis(req['text'],req.get('minus',False),float(req.get('fmin',0)),float(req.get('fmax',2e6)))
    chosen=req['models']; rows=[]; preds={}; downloads={}; plots={}
    for m in chosen:
        if m.startswith('EEC'):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'sample_25.csv';pd.DataFrame(np.c_[f,z.real,z.imag]).to_csv(path,index=False,header=False)
                info=eec.fit_file(path,SimpleNamespace(warburg=m=='EEC+W',fmin=0,fmax=np.inf,minus_zimag=False,out=Path(tmp)))
                d=pd.read_csv(Path(tmp)/'sample_25_fit.csv');pred=d.Zreal_fit.to_numpy()+1j*d.Zimag_fit.to_numpy();info.pop('file');info.pop('T_C');info.update(metrics(z,pred,9 if m=='EEC+W' else 8))
        elif m=='Lin-KK':
            (M,mu,pred),_=val.kk(f,z); info={'M':M,'mu':mu,'relative_RMSE_pct':100*np.sqrt(np.mean(abs((pred-z)/z)**2)),'flags':'screening_only'}
        elif m=='DRT':
            alpha=float(req.get('alpha',.01));
            if alpha<=0:raise ValueError('alpha must be positive')
            tau,g,pred=val.drt(f,z,alpha,req.get('drt_w',True)); ids,_=find_peaks(g,prominence=max(g)*.035)
            info={'alpha':alpha,'relative_RMSE_pct':100*np.sqrt(np.mean(abs((pred-z)/z)**2)), 'peak_count':len(ids),'flags':'regularization_dependent'}
            downloads['drt.csv']=csv(dict(tau_s=tau,gamma_ohm_per_ln_tau=g,inside_band=(tau>=1/(2*np.pi*f.max()))&(tau<=1/(2*np.pi*f.min()))))
            downloads['drt_peaks.csv']=csv(dict(tau_s=tau[ids],peak_Hz=1/(2*np.pi*tau[ids]),gamma=g[ids]))
            fig,ax=plt.subplots(figsize=(8,3.6));ax.semilogx(tau,g);ax.axvspan(tau.min(),1/(2*np.pi*f.max()),alpha=.1);ax.axvspan(1/(2*np.pi*f.min()),tau.max(),alpha=.1);ax.set(xlabel='Relaxation time (s)',ylabel='gamma (ohm / ln tau)',title='Nonnegative DRT');plots['DRT']=fig_png(fig)
        elif m.startswith('Blocking') or m.startswith('TLM'):
            blocking=m.startswith('Blocking'); model=m.split()[-1] if not blocking else 'simple'; limit=req.get('limit') if not blocking else None
            info,pred=fit_tlm(f,z,model,starts=int(req.get('starts',7)),limit=limit,blocking=blocking,arc=m=='Blocking + HF arc')
        else:raise ValueError('Unknown model '+m)
        rows.append(dict(model=m,**info));preds[m]=pred
    fig,axs=plt.subplots(1,2,figsize=(11,4.3));ax=axs[0];ax.plot(z.real,-z.imag,'o',mfc='none',ms=4,label='Measured');
    for name,p in preds.items():ax.plot(p.real,-p.imag,label=name)
    ax.set(xlabel="Z' (ohm)",ylabel="-Z'' (ohm)",title='Nyquist');ax.legend(fontsize=7);ax.set_aspect('equal',adjustable='datalim')
    for name,p in preds.items():axs[1].semilogx(f,100*abs((p-z)/z),label=name)
    axs[1].set(xlabel='Frequency (Hz)',ylabel='Complex relative residual (%)',title='Residual');axs[1].legend(fontsize=7);plots['Nyquist and residual']=fig_png(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.6));axs[0].loglog(f,abs(z),'o',mfc='none',ms=3);axs[1].semilogx(f,np.angle(z,deg=True),'o',mfc='none',ms=3)
    for m,p in preds.items():axs[0].loglog(f,abs(p),label=m);axs[1].semilogx(f,np.angle(p,deg=True),label=m)
    axs[0].set(xlabel='Frequency (Hz)',ylabel='|Z| (ohm)',title='Bode magnitude');axs[1].set(xlabel='Frequency (Hz)',ylabel='Phase (deg)',title='Bode phase');axs[1].legend(fontsize=7);plots['Bode']=fig_png(fig)
    data=dict(f_Hz=f,Zreal=z.real,Zimag=z.imag)
    for m,p in preds.items():data[m+'_Re']=p.real;data[m+'_Im']=p.imag;data[m+'_residual_pct']=100*abs((p-z)/z)
    downloads.update({'fit_summary.csv':csv(rows),'predictions.csv':csv(data)})
    return dict(rows=rows,plots=plots,downloads=downloads,n=len(f))

def kinetic_analysis(req):
    d=pd.read_csv(io.StringIO(req['text'].lstrip('\ufeff'))); kind=req['kind']; models=req['models']; T=d.T_C.to_numpy(float)+273.15
    eta=d.eta_mV.to_numpy(float)/1000 if 'eta_mV' in d else np.zeros(len(d)); y=d['I_A' if kind=='current' else 'Rct_ohm'].to_numpy(float)
    if len(y)<4 or not np.isfinite(np.r_[T,eta,y]).all() or np.any(T<=0) or (kind=='resistance' and np.any(y<=0)):raise ValueError('Need >=4 valid observations; T > 0 K, resistance > 0.')
    if kind=='current' and 'eta_mV' not in d:raise ValueError('Current data require eta_mV.')
    if np.max(abs(eta)/(KB*T))>100:raise ValueError('Overpotential / thermal voltage exceeds supported range.')
    if kind=='current' and np.max(abs(y))<=0:raise ValueError('All-zero current cannot identify kinetics.')
    if req.get('symmetric'):
        if kind!='resistance':raise ValueError('Symmetric factor only valid for equilibrium resistance.')
        if np.any(abs(eta)>1e-12):raise ValueError('R/2 requires identical electrodes at equilibrium.')
        y=y/2
    theta=d.theta.to_numpy(float) if 'theta' in d else np.full(len(d),.5); c=d.c_rel.to_numpy(float) if 'c_rel' in d else np.ones(len(d)); rows=[]; out=d.copy();out['measured_single_electrode']=y; predictions={}
    for m in models:
        if m=='CIET-inspired' and not {'theta','c_rel'}.issubset(d.columns):raise ValueError('CIET-inspired requires theta and c_rel columns.')
        if m=='CIET-inspired' and (not np.isfinite(np.r_[theta,c]).all() or np.any((theta<=0)|(theta>=1)) or np.any(c<=0)):raise ValueError('theta must be in (0,1), c_rel > 0.')
        def predict(p):
            scale=np.exp(p[1]); a=p[0]; v=[]
            if m=='BV':
                x=np.clip(eta/(KB*T),-100,100); I=scale*(np.exp(a*x)-np.exp(-(1-a)*x)); G=scale*(a*np.exp(a*x)+(1-a)*np.exp(-(1-a)*x))/(KB*T);return I if kind=='current' else 1/G
            for t,e,h,cr in zip(T,eta,theta,c):
                I,G=current_and_g(t,e,a,scale,'ciet' if m=='CIET-inspired' else 'mhc',h,cr);v.append(I if kind=='current' else 1/max(G,1e-300))
            return np.array(v)
        def res(p):
            v=predict(p);return (v-y)/max(abs(y)) if kind=='current' else np.log(v)-np.log(y)
        bounds=([.05,-60],[.95 if m=='BV' else 2,60]); initials=[.2,.5,.8] if m=='BV' else [.15,.6,1.2]
        fits=[least_squares(res,[a,np.log(max(np.median(abs(y)),1e-10)) if kind=='current' else np.log(1/max(np.median(y),1e-10)*.025)],bounds=bounds,max_nfev=250,x_scale='jac') for a in initials];r=min(fits,key=lambda x:x.cost);p=r.x;pred=predict(p);sv=np.linalg.svd(r.jac,compute_uv=False);cond=sv[0]/max(sv[-1],1e-300); N=len(y);rss=2*r.cost; flags=[]
        if cond>1e4:flags.append('ill_conditioned')
        if np.any(r.active_mask):flags.append('at_bound')
        if not r.success:flags.append('optimizer_failed')
        if np.max(abs(eta))<.03:flags.append('near_equilibrium_only')
        if np.ptp(T)>0:flags.append('constant_scale_across_T_assumption')
        if m=='CIET-inspired' and np.ptp(theta)==0:flags.append('vacancy_dependence_not_tested')
        if m=='BV' and np.allclose(eta,0):flags.append('alpha_unidentifiable')
        rows.append(dict(model=m,alpha_BV=p[0] if m=='BV' else None,lambda_eff_eV=p[0] if m!='BV' else None,I_scale_A=np.exp(p[1]),RMSE=np.sqrt(rss/N),AICc=N*np.log(max(rss/N,1e-300))+4+12/(N-3),jac_condition=cond,flags=';'.join(flags) or 'none'));out[m+'_prediction']=pred;predictions[m]=pred
    fig,ax=plt.subplots(figsize=(8,4));x=eta*1000 if np.ptp(eta)>0 and np.ptp(T)==0 and np.ptp(theta)==0 and np.ptp(c)==0 else np.arange(1,len(y)+1);order=np.argsort(x);ax.plot(x,y,'o',mfc='none',label='Measured');
    for m,p in predictions.items():ax.plot(x[order],p[order],'.-',label=m)
    ax.set(xlabel='Overpotential (mV)' if np.ptp(eta)>0 and np.ptp(T)==0 and np.ptp(theta)==0 and np.ptp(c)==0 else 'Observation index',ylabel='Current (A)' if kind=='current' else 'Single-electrode R (ohm)',title='Kinetic model comparison');ax.legend();return dict(rows=rows,plots={'Kinetics':fig_png(fig)},downloads={'kinetic_summary.csv':csv(rows),'kinetic_predictions.csv':out.to_csv(index=False)},n=len(y))

def arrhenius(req):
    d=pd.read_csv(io.StringIO(req['text'].lstrip('\ufeff')))
    d.columns=d.columns.str.strip()
    if not {'T_C','Rct_ohm'}.issubset(d.columns):
        raise ValueError('온도별 저항 CSV에는 T_C, Rct_ohm 열이 필요합니다. 원본 EIS라면 원본 EIS 다중 선택 모드를 사용하세요 (최소 3개 온도).')
    T=d['T_C'].to_numpy(float)+273.15; R=d['Rct_ohm'].to_numpy(float)
    if len(R)<3 or len(np.unique(T))<3 or not np.isfinite(np.r_[T,R]).all() or np.any(T<=0) or np.any(R<=0):raise ValueError('Need 3 distinct positive temperatures and positive R.')
    if 'eta_mV' in d and not np.allclose(d.eta_mV,0):raise ValueError('Use fixed equilibrium condition for Arrhenius analysis.')
    if req.get('symmetric'):R=R/2
    x=1000/T;y=np.log(R);p=np.polyfit(x,y,1);pred=np.polyval(p,x);ea=p[0]*8.314462618; r2=1-np.sum((y-pred)**2)/max(np.sum((y-y.mean())**2),1e-300); rows=[dict(Ea_kJ_mol=ea,ln_R0=p[1],R_squared=r2,log_R_RMSE=np.sqrt(np.mean((y-pred)**2)))]
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(x,y,'o',label='Measured');i=np.argsort(x);ax.plot(x[i],pred[i],label='Fit');ax.set(xlabel='1000/T (1/K)',ylabel='ln(R / ohm)',title='Apparent Arrhenius activation energy');ax.legend();return dict(rows=rows,plots={'Arrhenius':fig_png(fig)},downloads={'arrhenius_summary.csv':csv(rows),'arrhenius_predictions.csv':csv(dict(T_C=T-273.15,R_ohm=R,R_fit_ohm=np.exp(pred)))},n=len(R))


def arrhenius_dispatch(req):
    if req.get('mode') != 'raw':
        return arrhenius(req)
    files=req.get('files',[])
    if not 3<=len(files)<=30: raise ValueError('원본 EIS 파일을 서로 다른 온도로 3–30개 선택하세요 (권장 5개 이상).')
    if not req.get('confirmed'): raise ValueError('동일 전해액·전극·SOC·측정 조건임을 확인하세요.')
    branch=req.get('branch','slow'); model=req.get('model','EEC+W')
    if branch not in ('fast','slow','sum') or model not in ('EEC','EEC+W'): raise ValueError('Invalid model or branch')
    fmin=float(req.get('fmin',0)); fmax=float(req.get('fmax',2.1e6))
    if not np.isfinite([fmin,fmax]).all() or not 0<=fmin<fmax: raise ValueError('주파수 범위를 확인하세요.')
    metadata=[]
    for item in files:
        name=str(item['name']); match=re.fullmatch(r'(.+)_(-?\d+(?:\.\d+)?)(?:C)?\.(?:csv|txt|tsv)',name,re.I)
        if not match: raise ValueError(f'{name}: 파일명 끝에 _25.csv처럼 온도(°C)를 표시하세요.')
        metadata.append((match[1].casefold(),float(match[2]),name,item['text']))
    if len({x[0] for x in metadata})!=1: raise ValueError('동일한 조성/전극 파일명 접두사만 선택하세요. 서로 다른 조성은 별도로 분석하세요.')
    if len({x[1] for x in metadata})!=len(metadata): raise ValueError('온도 중복: 반복 셀은 별도 시리즈로 분석하세요.')
    if any(x[1]<=-273.15 for x in metadata): raise ValueError('Invalid temperature')
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for i,(_,T,name,text) in enumerate(sorted(metadata,key=lambda x:x[1])):
            try:
                f,z=parse_eis(text,req.get('minus',False),fmin,fmax)
                path=Path(tmp)/f'sample_{i}_{T:g}.csv'
                pd.DataFrame(np.c_[f,z.real,z.imag]).to_csv(path,index=False,header=False)
                info=eec.fit_file(path,SimpleNamespace(warburg=model=='EEC+W',fmin=0,fmax=np.inf,minus_zimag=False,out=Path(tmp)))
            except Exception as ex: raise ValueError(f'{name}: {ex}') from ex
            info.update(file=name,T_C=T,model=model)
            info['R_selected_cell_ohm']=info['R_fast_ohm']+info['R_slow_ohm'] if branch=='sum' else info['R_'+branch+'_ohm']
            rows.append(info)
    d=pd.DataFrame(rows)
    transfer=pd.DataFrame({'T_C':d.T_C,'Rct_ohm':d.R_selected_cell_ohm/(2 if req.get('symmetric') else 1),'eta_mV':0,'source_file':d.file,'resistance_definition':branch,'flags':d['flags']})
    result=arrhenius({'text':transfer.to_csv(index=False),'symmetric':False})
    result['rows'][0].update(model=model,resistance_definition=branch,flagged_spectra=sum(r['flags']!='none' for r in rows),resistance_basis='single electrode (R/2)' if req.get('symmetric') else 'measured cell')
    result['downloads']['arrhenius_summary.csv']=csv(result['rows'])
    result['downloads']['eis_fit_summary.csv']=csv(rows)
    result['downloads']['arrhenius_input.csv']=transfer.to_csv(index=False)
    result['detail_rows']=[{k:r[k] for k in ('file','T_C','R_fast_ohm','R_slow_ohm','R_selected_cell_ohm','relative_complex_rmse','flags')} for r in rows]
    result['note']='Fast/Slow은 시간상수 기준의 유효 저항이며 Rct 자동 할당이 아닙니다. 경고가 있는 점도 포함한 예비 Ea입니다. 물리적 할당 및 동일 SOC 확인 필요. arrhenius_input.csv에는 선택한 R/2가 이미 반영되어 있습니다.'
    return result
