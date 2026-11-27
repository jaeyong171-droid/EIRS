"""Current-controlled transient single porous electrode, finite volumes + backward Euler.
cm, s, A, mol, V. Positive applied J = delithiation; x=0 fixed salt reservoir.
No counter electrode, separator dynamics, double layer, film growth or thermal physics.
"""
import io
import numpy as np
import pandas as pd
from scipy.linalg import solve as lsolve
from scipy.optimize import root
import core, ciet, porous
from matplotlib import pyplot as plt
F=96485.33212


def config(req):
    p=porous.parameters(dict(req,mode='galvanostatic'))
    for k,default,lo,hi in [('radius_um',4,0.1,50),('Ds_cm2s',1e-10,1e-14,1e-5),('duration_s',1800,1,86400),('dt_s',10,.1,300),('U_ref_V',3.8,-1,6),('U_slope_V',-1.2,-10,10),('V_min',3,-1,6),('V_max',4.3,-1,6)]:
        v=float(req.get(k,default))
        if not np.isfinite(v) or not lo<=v<=hi:raise ValueError(f'{k}: allowed [{lo}, {hi}]')
        p[k]=v
    for k,default,lo,hi in [('nx',12,4,64),('nr',12,4,64)]:
        v=float(req.get(k,default))
        if not np.isfinite(v) or v!=int(v) or not lo<=v<=hi:raise ValueError(f'{k}: integer [{lo}, {hi}]')
        p[k]=int(v)
    if p['duration_s']/p['dt_s']>2000:raise ValueError('Maximum 2000 nominal time steps. Increase dt or shorten duration.')
    if p['V_min']>=p['V_max']:raise ValueError('V_min must be below V_max')
    txt=req.get('ocp_csv','').strip();p['ocp_csv']=txt
    if txt:
        df=pd.read_csv(io.StringIO(txt)); a=df[['theta','U_V']].to_numpy(float);a=a[a[:,0].argsort()]
        if len(a)<2 or not np.isfinite(a).all() or a[0,0]<0 or a[-1,0]>1 or np.any(np.diff(a[:,0])<=0):raise ValueError('OCP CSV requires unique increasing theta in [0,1] and U_V, at least 2 rows')
        if not a[0,0]<p['theta']<a[-1,0]:raise ValueError('Initial theta outside OCP table interior')
        p['ocp_table']=a
    else:p['ocp_table']=None
    return p


def solve(p):
    n,m=p['nx'],p['nr'];L=p['thickness_um']*1e-4;dx=L/n;R=p['radius_um']*1e-4;dr=R/m
    eps=p['porosity'];k=p['kappa_mScm']*.001*eps/p['tortuosity'];sig=p['sigma_Scm'];D=p['D_bulk_cm2s']*eps/p['tortuosity'];Ds=p['Ds_cm2s'];q=p['capacity_mAhcm3']*3.6;J=p['current_mAcm2']*.001
    T=p['T_C']+273.15;vt=ciet.KB*T;c0=p['c0_M']*.001;a0=p['a_Li'];th0=p['theta'];tp=p['tplus'];con=p['concentration'];model=p['model'];alpha=p['alpha'];table=p['ocp_table']
    thlo=max(.001,table[0,0] if table is not None else 0);thhi=min(.999,table[-1,0] if table is not None else 1)
    def U(th):return np.interp(th,table[:,0],table[:,1]) if table is not None else p['U_ref_V']+p['U_slope_V']*(th-th0)
    def unit(eta,th,a):return ciet.rates(T,eta,th,a,p['lambda_eV'],p['w_ads_eV'],p['barrier_eV'],1.,model,alpha)
    j0=p['j0_mAcm3']*.001
    scale=(j0/float(unit(0,th0,a0)[0]) if p['scale_mode']=='matched' else p['scale_Acm3']) if model in ('ECIT','ICET') else j0
    # Matched scale is calibrated once at initial state, NOT reset every step.
    if model in ('ECIT','ICET'):j0=scale*float(unit(0,th0,a0)[0])
    rf=np.linspace(0,R,m+1);vol=np.diff(rf**3)/3;weights=vol/vol.sum();A=np.zeros((m,m))
    for i in range(m-1):
        g=Ds*rf[i+1]**2/dr;A[i,i]-=g/vol[i];A[i,i+1]+=g/vol[i];A[i+1,i]+=g/vol[i+1];A[i+1,i+1]-=g/vol[i+1]
    b=np.zeros(m);b[-1]=-1/(q*weights[-1])
    B=np.zeros((n,n));bc=np.zeros(n)
    for i in range(n-1):
        g=D/(eps*dx**2);B[i,i]-=g;B[i,i+1]+=g;B[i+1,i]+=g;B[i+1,i+1]-=g
    B[0,0]-=2*D/(eps*dx**2);bc[0]=2*D/(eps*dx**2)*c0
    th=np.full((n,m),th0);c=np.full(n,c0);jref=max(abs(J)/L,j0,1e-9);x=(np.arange(n)+.5)*dx
    guess=np.r_[np.full(n,J/L/jref),float(U(th0))/vt+J/L/max(j0,1e-20)]
    def step(h,th,c,guess):
        # Linear implicit diffusion solves are eliminated analytically from nonlinear reaction solve.
        M=np.eye(m)-h*A;base=lsolve(M,th.T).T;gain=lsolve(M,h*b)
        if con:
            N=np.eye(n)-h*B;cb=lsolve(N,c+h*bc);cg=lsolve(N,np.eye(n)*h*(1-tp)/(F*eps))
        else:cb=np.full(n,c0);cg=np.zeros((n,n))
        def state(z):
            j=z[:-1]*jref;v=z[-1]*vt;ts=base+j[:,None]*gain;cs=cb+cg@j
            # Flux-consistent first-order reconstruction of surface value after positive time.
            surface=ts[:,-1]-j*R*dr/(6*q*Ds) if h>0 else ts[:,-1]
            cc=np.clip(cs,c0*1e-8,c0*100);st=np.clip(surface,thlo,thhi)
            il=np.r_[-J,-J+np.cumsum(j)*dx];is_=-J-il
            pl=np.r_[-il[0]*dx/(2*k),-il[0]*dx/(2*k)+np.cumsum(-il[1:n]*dx/k)]+2*vt*(1-tp)*p['chi']*np.log(cc/c0)
            ps=np.r_[0.,np.cumsum(-is_[1:n]*dx/sig)];ps+=v+is_[-1]*dx/(2*sig)-ps[-1]
            eta=ps-pl-U(st);a=a0*cc/c0;e=np.clip(eta,-.8,.8)
            if model in ('ECIT','ICET'):rate=scale*unit(e,st,a)[2]
            elif model=='BV':
                i0=j0*(a/a0)**(1-alpha)*(st/th0)**alpha*((1-st)/(1-th0));rate=i0*(np.exp((1-alpha)*e/vt)-np.exp(-alpha*e/vt))
            else:rate=j0*e/vt
            return j,v,ts,cs,surface,eta,rate,il,is_,pl,ps
        def residual(z):
            j,v,ts,cs,surface,eta,rate,*_=state(z);return np.r_[(j-rate)/jref,(j.mean()-J/L)/jref]
        r=root(residual,guess,tol=1e-9)
        if not np.isfinite(r.x).all() or np.max(abs(residual(r.x)))>1e-6:raise ValueError('kinetic/transport nonlinear solver did not converge')
        j,v,ts,cs,surface,eta,rate,il,is_,pl,ps=state(r.x)
        if not np.isfinite(np.r_[ts.ravel(),cs,surface,eta]).all() or min(ts.min(),surface.min())<=thlo or max(ts.max(),surface.max())>=thhi:raise ValueError('solid filling fraction or OCP table limit reached')
        if cs.min()<.02*c0 or cs.max()>5*c0:raise ValueError('salt concentration validity limit reached')
        if np.max(abs(eta))>.3:raise ValueError('local overpotential exceeds ±300 mV model screen')
        return r.x,(j,v,ts,cs,surface,eta,il,is_,pl,ps)
    rows=[];profiles=[];radials=[];warnings=set();t=0.;salt_boundary=0.;max_soliderr=0.;max_salterr=0.;max_currenterr=0.;steps=0
    def record(t,z,s):
        nonlocal max_soliderr,max_salterr,max_currenterr
        j,v,ts,cs,surf,eta,il,is_,pl,ps=s;mean=float(np.mean(ts@weights));theory=th0-J*t/(L*q);se=abs(mean-theory);max_soliderr=max(se,max_soliderr)
        ce=abs(eps*L*(cs.mean()-c0)-((1-tp)*J*t/F+salt_boundary)) if con else 0.;max_salterr=max(max_salterr,ce)
        ie=abs(j.sum()*dx-J);max_currenterr=max(max_currenterr,ie)
        if model=='ECIT' and np.any(abs(unit(eta,surf,a0*cs/c0)[4]*vt)>=p['lambda_eV']):warnings.add('ECIT formal overpotential exceeds normal-regime screen at some states.')
        if cs.min()<.5*c0 or cs.max()>1.5*c0:warnings.add('Large concentration change: constant coefficients / ideal activity may be invalid.')
        if np.max(abs(eta))>.15:warnings.add('Local |eta| >150 mV: check kinetic law and side reactions.')
        rows.append(dict(time_s=t,voltage_V=v,capacity_mAhcm2=abs(J)*t/3.6,mean_theta=mean,expected_theta=theory,min_surface_theta=float(surf.min()),max_surface_theta=float(surf.max()),min_c_M=float(cs.min()*1000),max_c_M=float(cs.max()*1000),peak_to_mean=float(max(abs(j))/max(abs(J/L),1e-30)) if J else None,max_abs_eta_mV=float(max(abs(eta))*1000),solid_balance_abs_theta=se,salt_balance_molcm2=ce,current_balance_Acm2=ie))
    guess,s=step(0,th,c,guess);record(t,guess,s);stop='duration reached'
    if not p['V_min']<s[1]<p['V_max']:stop='initial voltage outside cutoff'
    else:
        hnom=p['dt_s'];hmin=max(.001,min(.1,hnom/128));guard=0
        while t<p['duration_s']-1e-9:
            h=min(hnom,p['duration_s']-t);guard+=1
            if guard>4000:stop='step limit reached';break
            while True:
                try:
                    z,ss=step(h,th,c,guess);cross=not p['V_min']<ss[1]<p['V_max']
                    if cross and h>hmin: h/=2;continue
                except ValueError as exc:
                    if h>hmin:h/=2;continue
                    stop='stopped at last valid state: '+str(exc);ss=None
                break
            if ss is None:break
            guess,s=z,ss;t+=h;steps+=1;th=s[2];c=s[3]
            if con:salt_boundary+=h*2*D*(c0-c[0])/dx
            record(t,guess,s)
            if cross:stop='upper voltage cutoff' if s[1]>=p['V_max'] else 'lower voltage cutoff';break
    j,v,ts,cs,surf,eta,il,is_,pl,ps=s
    prof=pd.DataFrame(dict(depth_um=x*1e4,reaction_mAcm3=j*1000,particle_mean_theta=ts@weights,surface_theta=surf,concentration_M=cs*1000,eta_mV=eta*1000,phi_s_V=ps,phi_l_V=pl))
    rad=pd.DataFrame(dict(depth_um=np.repeat(x*1e4,m),radius_um=np.tile((rf[:-1]+dr/2)*1e4,n),theta=ts.ravel()))
    summary=dict(stop_reason=stop,elapsed_s=t,steps=steps,current_mAcm2=J*1000,final_voltage_V=v,capacity_mAhcm2=abs(J)*t/3.6,initial_theta=th0,final_mean_theta=rows[-1]['mean_theta'],max_solid_balance_abs_theta=max_soliderr,max_salt_balance_molcm2=max_salterr,max_current_balance_Acm2=max_currenterr)
    if max_soliderr>1e-6 or max_salterr>1e-9 or max_currenterr>1e-7:raise ValueError('Conservation check failed')
    return summary,pd.DataFrame(rows),prof,rad,sorted(warnings)


def analyze(req):
    p=config(req);s,d,pr,rad,w=solve(p);plots={}
    def plot(name,x,ys,xlabel,ylabel):
        fig,ax=plt.subplots(figsize=(7.4,4.1))
        for label,y in ys:ax.plot(x,y,label=label)
        ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.2)
        if len(ys)>1:ax.legend()
        fig.tight_layout();plots[name]=core.fig_png(fig)
    plot('Voltage response',d.capacity_mAhcm2,[('Voltage',d.voltage_V)],'Transferred capacity (mAh/cm²)','Electrode voltage (V)')
    plot('Solid lithium evolution',d.time_s,[('Mean',d.mean_theta),('Min surface',d.min_surface_theta),('Max surface',d.max_surface_theta)],'Time (s)','Li filling fraction')
    plot('Electrolyte evolution',d.time_s,[('Minimum',d.min_c_M),('Maximum',d.max_c_M)],'Time (s)','Salt concentration (M)')
    plot('Final through-thickness profile',pr.depth_um,[('Mean',pr.particle_mean_theta),('Surface',pr.surface_theta)],'Depth (µm)','Li filling fraction')
    plot('Final reaction distribution',pr.depth_um,[('Reaction',pr.reaction_mAcm3)],'Depth (µm)','Volumetric reaction (mA/cm³)')
    fig,ax=plt.subplots(figsize=(7.4,4.1));mat=rad.theta.to_numpy().reshape(p['nx'],p['nr']);im=ax.imshow(mat.T,origin='lower',aspect='auto',extent=[0,p['thickness_um'],0,p['radius_um']]);fig.colorbar(im,ax=ax,label='Li filling fraction');ax.set(xlabel='Electrode depth (µm)',ylabel='Particle radius coordinate (µm)');fig.tight_layout();plots['Final particle lithium map']=core.fig_png(fig)
    downloads={'transient_history.csv':d.to_csv(index=False),'transient_final_depth.csv':pr.to_csv(index=False),'transient_final_particles.csv':rad.to_csv(index=False),'transient_summary.csv':pd.DataFrame([s]).to_csv(index=False),'transient_inputs.csv':pd.DataFrame([{k:v for k,v in p.items() if k!='ocp_table'}]).to_csv(index=False)}
    comparison=[]
    if req.get('sweep') is True:
        histories=[]
        for factor in (.5,1.,2.):
            if factor==1.: ss,dd,ww=s,d,list(w)
            else:
                try:ss,dd,_,_,ww=solve(config(dict(req,current_mAcm2=p['current_mAcm2']*factor)))
                except ValueError as exc:
                    w.append(f'{factor:g}x current: {exc}');continue
            comparison.append(dict(factor=factor,**ss));histories.append(dd.assign(current_factor=factor));w.extend(f'{factor:g}x current: {x}' for x in list(ww))
        if histories:
            fig,ax=plt.subplots(figsize=(7.4,4.1))
            for h in histories:ax.plot(h.capacity_mAhcm2,h.voltage_V,label=f"{h.current_factor.iloc[0]:g}x current")
            ax.set(xlabel='Transferred capacity (mAh/cm²)',ylabel='Electrode voltage (V)');ax.legend();fig.tight_layout();plots['Current sweep']=core.fig_png(fig)
            downloads['transient_current_sweep.csv']=pd.concat(histories,ignore_index=True).to_csv(index=False)
    return dict(summary=s,comparison=comparison,plots=plots,downloads=downloads,warnings=list(dict.fromkeys(w)),notes='Current-controlled single electrode vs ideal electrolyte reference; not full-cell voltage. Positive J = delithiation. Constant transport/temperature, ideal activity c/c0, fixed separator reservoir, no counter electrode or double-layer. Default OCP is illustrative. Electrolyte potential uses Li-reference convention (eta = phi_s - phi_e - U); no separate Nernst concentration term. Matched kinetics calibrated at initial state only. Cutoff localized by step halving, not exact event integration.')
