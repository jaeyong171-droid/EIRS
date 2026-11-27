"""Isothermal, constant-current, x-r finite-volume full cell (CIET limiting laws).
cm, s, mol, A, V. x = negative CC -> positive CC; J>0 charge.
No side reactions, double layer, thermal physics or general CIET crossover.
"""
import numpy as np
import pandas as pd
from scipy.linalg import solve as lsolve
from scipy.optimize import root
import transient, ciet
F=96485.33212

def defaults():
    return dict(T_C=25,current_mAcm2=1,duration_s=600,dt_s=10,V_min=2.7,V_max=4.25,c0_M=1,kappa_mScm=9,D_bulk_cm2s=2e-6,tplus=.4,chi=1,separator_um=20,separator_porosity=.45,separator_tortuosity=2,ns=4,nx=8,nr=8,
        negative=dict(model='BV',thickness_um=75,theta=.4,U_ref_V=.15,U_slope_V=-.25,capacity_mAhcm3=480,radius_um=6,Ds_cm2s=2e-10,j0_mAcm3=180,porosity=.32,tortuosity=3,sigma_Scm=.5),
        positive=dict(model='ECIT',thickness_um=70,theta=.65,U_ref_V=3.85,U_slope_V=-1.2,capacity_mAhcm3=500,radius_um=4,Ds_cm2s=1e-10,j0_mAcm3=100,porosity=.30,tortuosity=3,sigma_Scm=.5))

def config(req):
    p=defaults(); p.update({k:v for k,v in req.items() if k not in ('negative','positive')})
    bounds=dict(T_C=(-40,80),current_mAcm2=(-30,30),duration_s=(1,14400),dt_s=(.2,120),V_min=(0,6),V_max=(0,6),c0_M=(.05,5),kappa_mScm=(.1,100),D_bulk_cm2s=(1e-9,1e-3),tplus=(0,1),chi=(.01,10),separator_um=(5,100),separator_porosity=(.05,.9),separator_tortuosity=(1,20),nx=(4,32),nr=(4,32),ns=(2,16))
    for k,(lo,hi) in bounds.items():
        v=float(p[k]);
        if not np.isfinite(v) or not lo<=v<=hi:raise ValueError(f'{k}: expected [{lo}, {hi}]')
        if k in ('nx','nr','ns') and v!=int(v):raise ValueError(f'{k}: integer required')
        p[k]=int(v) if k in ('nx','nr','ns') else v
    if p['V_min']>=p['V_max'] or p['duration_s']/p['dt_s']>1200:raise ValueError('Invalid cutoff or >1200 nominal steps')
    for side in ('negative','positive'):
        ep=defaults()[side]|req.get(side,{})
        ep.update({k:p[k] for k in ('T_C','current_mAcm2','duration_s','dt_s','c0_M','kappa_mScm','D_bulk_cm2s','tplus','chi','nx','nr')})
        # electrode-specific voltage bounds are not cell bounds
        ep.update(V_min=-1,V_max=6,concentration=True)
        p[side]=transient.config(ep)
    return p

def solve(req):
    p=config(req);n,m,s=p['nx'],p['nr'],p['ns'];N=2*n+s;J=p['current_mAcm2']*.001;T=p['T_C']+273.15;vt=ciet.KB*T;c0=p['c0_M']*.001;tp=p['tplus'];chi=p['chi']
    neg,pos=p['negative'],p['positive'];active=np.r_[np.arange(n),np.arange(n+s,N)];sl=[slice(0,n),slice(n+s,N)];dx=np.r_[np.full(n,neg['thickness_um']*1e-4/n),np.full(s,p['separator_um']*1e-4/s),np.full(n,pos['thickness_um']*1e-4/n)];xf=np.r_[0,np.cumsum(dx)];x=xf[:-1]+dx/2
    eps=np.r_[np.full(n,neg['porosity']),np.full(s,p['separator_porosity']),np.full(n,pos['porosity'])];tau=np.r_[np.full(n,neg['tortuosity']),np.full(s,p['separator_tortuosity']),np.full(n,pos['tortuosity'])];k=p['kappa_mScm']*.001*eps/tau;D=p['D_bulk_cm2s']*eps/tau
    # Conservative FV salt flux across interfaces (harmonic resistance).
    B=np.zeros((N,N));mass=eps*dx
    for i in range(N-1):
        g=1/(dx[i]/(2*D[i])+dx[i+1]/(2*D[i+1]));B[i,i]-=g/mass[i];B[i,i+1]+=g/mass[i];B[i+1,i]+=g/mass[i+1];B[i+1,i+1]-=g/mass[i+1]
    parts=[]
    for ep in (neg,pos):
        R=ep['radius_um']*1e-4;dr=R/m;rf=np.linspace(0,R,m+1);vol=np.diff(rf**3)/3;w=vol/vol.sum();q=ep['capacity_mAhcm3']*3.6;Ds=ep['Ds_cm2s'];A=np.zeros((m,m))
        for i in range(m-1):
            g=Ds*rf[i+1]**2/dr;A[i,i]-=g/vol[i];A[i,i+1]+=g/vol[i];A[i+1,i]+=g/vol[i+1];A[i+1,i+1]-=g/vol[i+1]
        b=np.zeros(m);b[-1]=-1/(q*w[-1]);tab=ep['ocp_table'];lo=max(.001,tab[0,0] if tab is not None else 0);hi=min(.999,tab[-1,0] if tab is not None else 1)
        j0=ep['j0_mAcm3']*.001;model=ep['model'];theta=ep['theta'];a0=ep['a_Li'];alpha=ep['alpha']
        scale=ep['scale_Acm3'] if ep['scale_mode']=='reference' else j0/float(ciet.rates(T,0,theta,a0,ep['lambda_eV'],ep['w_ads_eV'],ep['barrier_eV'],1,model,alpha)[0]) if model in ('ECIT','ICET') else j0
        parts.append(dict(ep=ep,A=A,b=b,w=w,q=q,R=R,dr=dr,Ds=Ds,lo=lo,hi=hi,tab=tab,j0=j0,scale=scale))
    def U(z,th):
        ep=z['ep'];tab=z['tab'];return np.interp(th,tab[:,0],tab[:,1]) if tab is not None else ep['U_ref_V']+ep['U_slope_V']*(th-ep['theta'])
    th=[np.full((n,m),z['ep']['theta']) for z in parts];c=np.full(N,c0);refs=np.array([max(abs(J)/sum(dx[a]),z['j0'],1e-8) for a,z in zip(sl,parts)]);jref=np.repeat(refs,n)
    guess=np.r_[np.full(n,-J/sum(dx[sl[0]])/refs[0]),np.full(n,J/sum(dx[sl[1]])/refs[1]),U(parts[0],neg['theta'])/vt,U(parts[1],pos['theta'])/vt]
    def step(h,th,c,guess):
        base=[];gain=[]
        for z,t in zip(parts,th):
            M=np.eye(m)-h*z['A'];base.append(lsolve(M,t.T).T);gain.append(lsolve(M,h*z['b']))
        Nmat=np.eye(N)-h*B;cb=lsolve(Nmat,c);cg=lsolve(Nmat,np.eye(N)[:,active]* (h*(1-tp)/F/eps[active]))
        def state(y):
            ja=y[:2*n]*jref;j=np.zeros(N);j[active]=ja;cs=cb+cg@ja;cc=np.clip(cs,c0*1e-7,c0*100)
            il=np.r_[0,np.cumsum(j*dx)];is_=-J-il
            # integrate potential on FV faces with linear within-cell current (center reconstruction)
            eface=np.r_[0,np.cumsum(-.5*(il[:-1]+il[1:])*dx/k)];pl=eface[:-1]-(.75*il[:-1]+.25*il[1:])*dx/(2*k)+2*vt*(1-tp)*chi*np.log(cc/c0)
            ps=np.full(N,np.nan);etas=[];rates=[];surfs=[];ts=[]
            for z,a,bb,gg,idx in zip(parts,sl,base,gain,range(2)):
                ep=z['ep'];jj=j[a];tt=bb+jj[:,None]*gg;surf=tt[:,-1]-(jj*z['R']*z['dr']/(6*z['q']*z['Ds']) if h else 0);st=np.clip(surf,z['lo'],z['hi']);aa=ep['a_Li']*cc[a]/c0;sig=ep['sigma_Scm'];d=dx[a];i0=is_[a.start:a.stop];i1=is_[a.start+1:a.stop+1];delta=-.5*(i0+i1)*d/sig;rel=np.r_[0,np.cumsum(delta)[:-1]]-(.75*i0+.25*i1)*d/(2*sig);ps[a]=y[-2+idx]*vt+rel-(delta.sum() if idx else 0);eta=ps[a]-pl[a]-U(z,st);e=np.clip(eta,-.8,.8);alpha=ep['alpha']
                if ep['model'] in ('ECIT','ICET'):rate=z['scale']*ciet.rates(T,e,st,aa,ep['lambda_eV'],ep['w_ads_eV'],ep['barrier_eV'],1,ep['model'],alpha)[2]
                elif ep['model']=='BV':rate=z['j0']*(aa/ep['a_Li'])**(1-alpha)*(st/ep['theta'])**alpha*((1-st)/(1-ep['theta']))*(np.exp((1-alpha)*e/vt)-np.exp(-alpha*e/vt))
                else:rate=z['j0']*e/vt
                ts.append(tt);surfs.append(surf);etas.append(eta);rates.append(rate)
            return j,cs,ts,surfs,etas,np.concatenate(rates),il,is_,pl,ps,(y[-1]-y[-2])*vt
        def residual(y):
            j,cs,ts,surf,eta,r,*_=state(y);return np.r_[(j[active]-r)/jref,[(np.sum(j[a]*dx[a])-sign*J)/(ref*sum(dx[a])) for a,sign,ref in zip(sl,(-1,1),refs)]]
        sol=root(residual,guess,tol=1e-9);err=np.max(abs(residual(sol.x)))
        if not np.isfinite(sol.x).all() or not np.isfinite(err) or err>1e-7:raise ValueError('nonlinear solver did not converge')
        st=state(sol.x);j,cs,ts,surf,eta=st[:5]
        if not np.isfinite(cs).all() or cs.min()<.02*c0 or cs.max()>5*c0:raise ValueError('salt concentration outside model range')
        for z,tt,ss,ee in zip(parts,ts,surf,eta):
            if not np.isfinite(tt).all() or not np.isfinite(ss).all() or min(tt.min(),ss.min())<=z['lo'] or max(tt.max(),ss.max())>=z['hi']:raise ValueError('solid or OCP table limit')
            if not np.isfinite(ee).all() or max(abs(ee))>.3:raise ValueError('local overpotential outside ±300 mV screen')
        return sol.x,st
    initial_solid=sum(z['q']*sum(dx[a])*z['ep']['theta']/F for z,a in zip(parts,sl));initial_salt=np.sum(mass*c);rows=[];warnings=set();t=0.;stop='duration reached'
    def record(t,st):
        j,cs,ts,surf,eta,rate,il,is_,pl,ps,v=st;means=[float(np.mean(tt@z['w'])) for z,tt in zip(parts,ts)];expected=[z['ep']['theta']-sign*J*t/(z['q']*sum(dx[a])) for z,a,sign in zip(parts,sl,(-1,1))];solid=sum(z['q']*sum(dx[a])*mm/F for z,a,mm in zip(parts,sl,means));salt=np.sum(mass*cs);ce=max(abs(np.sum(j[a]*dx[a])-sgn*J) for a,sgn in zip(sl,(-1,1)))
        for z,a,ss,ee in zip(parts,sl,surf,eta):
            ep=z['ep'];aa=ep['a_Li']*cs[a]/c0
            if ep['model']=='ECIT' and np.any(abs(ciet.rates(T,ee,ss,aa,ep['lambda_eV'],ep['w_ads_eV'],ep['barrier_eV'],1,'ECIT',ep['alpha'])[4]*vt)>=ep['lambda_eV']):warnings.add('ECIT formal overpotential outside normal-regime screen; quantitative use not justified.')
        if cs.min()<.5*c0 or cs.max()>1.5*c0:warnings.add('Large salt variation; constant coefficients/ideal activity may fail.')
        if max(max(abs(e)) for e in eta)>.15:warnings.add('Local |eta| >150 mV; verify side reactions and kinetics.')
        rows.append(dict(time_s=t,voltage_V=v,capacity_mAhcm2=abs(J)*t/3.6,theta_negative=means[0],theta_positive=means[1],min_salt_M=cs.min()*1000,max_salt_M=cs.max()*1000,solid_balance_molcm2=abs(solid-initial_solid),salt_balance_molcm2=abs(salt-initial_salt),current_balance_Acm2=ce,max_theta_balance=max(abs(np.array(means)-expected))))
    guess,st=step(0,th,c,guess);record(0,st)
    if not p['V_min']<st[-1]<p['V_max']:stop='initial voltage outside cutoff'
    else:
        for _ in range(2400):
            if t>=p['duration_s']-1e-9:break
            h=min(p['dt_s'],p['duration_s']-t);hmin=min(.05,p['dt_s']/128)
            while True:
                try:
                    g,ss=step(h,th,c,guess);cross=not p['V_min']<ss[-1]<p['V_max']
                    if cross and h>hmin:h/=2;continue
                except ValueError as e:
                    if h>hmin:h/=2;continue
                    stop='last valid state: '+str(e);ss=None
                break
            if ss is None:break
            t+=h;guess,st=g,ss;c=st[1];th=st[2];record(t,st)
            if cross:stop='upper voltage cutoff' if st[-1]>=p['V_max'] else 'lower voltage cutoff';break
        else:stop='step limit reached'
    d=pd.DataFrame(rows);j,cs,ts,surf,eta,rate,il,is_,pl,ps,v=st
    if d.max_theta_balance.max()>1e-6 or d.salt_balance_molcm2.max()>1e-9 or d.current_balance_Acm2.max()>1e-8 or d.solid_balance_molcm2.max()>1e-9:raise ValueError('Conservation check failed')
    profile=pd.DataFrame(dict(x_um=x*1e4,region=['negative']*n+['separator']*s+['positive']*n,salt_M=cs*1000,reaction_mAcm3=j*1000,phi_e_V=pl,phi_s_V=ps,ionic_mAcm2=(il[:-1]+il[1:])*500,electronic_mAcm2=(is_[:-1]+is_[1:])*500,surface_theta=np.r_[surf[0],np.full(s,np.nan),surf[1]],eta_mV=np.r_[eta[0],np.full(s,np.nan),eta[1]]*1000))
    radial=pd.concat([pd.DataFrame(dict(region=side,x_um=np.repeat(x[a]*1e4,m),r_um=np.tile((np.arange(m)+.5)*z['dr']*1e4,n),theta=tt.ravel())) for side,a,z,tt in zip(('negative','positive'),sl,parts,ts)],ignore_index=True)
    summary=dict(stop_reason=stop,elapsed_s=t,final_voltage_V=v,capacity_mAhcm2=abs(J)*t/3.6,max_solid_balance_molcm2=d.solid_balance_molcm2.max(),max_salt_balance_molcm2=d.salt_balance_molcm2.max(),max_current_balance_Acm2=d.current_balance_Acm2.max(),max_theta_balance=d.max_theta_balance.max())
    return summary,d,profile,radial,sorted(warnings)
