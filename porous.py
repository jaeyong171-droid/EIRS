"""Frozen-state 1D porous electrode, current conservation with ECIT/ICET kinetics.
Units: cm, A, mol, V, s. x=0 separator, x=L collector, anodic current positive.
Optional quasi-steady ideal electrolyte diffusion with fixed separator concentration.
No time integration, solid diffusion, separator/counter electrode, or thermal model.
"""
import numpy as np
import pandas as pd
from scipy.integrate import solve_bvp, simpson, cumulative_trapezoid
import core, ciet
from matplotlib import pyplot as plt
F=96485.33212

def parameters(req):
    defaults=dict(T_C=25,theta=.5,a_Li=1,lambda_eV=.25,w_ads_eV=-.015,barrier_eV=.05,alpha=.5,
        thickness_um=70,porosity=.30,tortuosity=3,kappa_mScm=9,sigma_Scm=.5,area_cm2=1.53938,
        j0_mAcm3=100,scale_Acm3=2,capacity_mAhcm3=450,eta_mV=50,current_mAcm2=.5,
        c0_M=1,D_bulk_cm2s=2e-6,tplus=.4,chi=1)
    p={k:float(req.get(k,v)) for k,v in defaults.items()}
    p.update(model=req.get('model','ECIT'),mode=req.get('mode','potentiostatic'),scale_mode=req.get('scale_mode','matched'),concentration=req.get('concentration',False) is True)
    bounds=dict(T_C=(-53,100),theta=(.001,.999),a_Li=(.001,100),lambda_eV=(.03,2),w_ads_eV=(-.3,.3),barrier_eV=(0,1),alpha=(.1,.9),thickness_um=(1,500),porosity=(.03,.9),tortuosity=(1,30),kappa_mScm=(.01,100),sigma_Scm=(1e-5,1e5),area_cm2=(.001,1000),j0_mAcm3=(.0001,1e5),scale_Acm3=(1e-8,1e5),capacity_mAhcm3=(1,3000),eta_mV=(-300,300),current_mAcm2=(-100,100),c0_M=(.01,5),D_bulk_cm2s=(1e-9,1e-3),tplus=(0,1),chi=(.01,10))
    for k,(lo,hi) in bounds.items():
        if not np.isfinite(p[k]) or not lo<=p[k]<=hi:raise ValueError(f'{k}: allowed [{lo}, {hi}]')
    if p['model'] not in ('ECIT','ICET','BV','Linear') or p['mode'] not in ('potentiostatic','galvanostatic') or p['scale_mode'] not in ('matched','reference'):raise ValueError('Unknown model/mode')
    if p['scale_mode']=='reference' and p['model'] not in ('ECIT','ICET'):raise ValueError('Reference scale is for ECIT/ICET; BV/Linear use matched j0.')
    return p

def solve(p,tol=2e-7,nodes=61):
    T=p['T_C']+273.15; vt=ciet.KB*T; L=p['thickness_um']*1e-4; k=p['kappa_mScm']*1e-3*p['porosity']/p['tortuosity']; sig=p['sigma_Scm']; D=p['D_bulk_cm2s']*p['porosity']/p['tortuosity']; c0=p['c0_M']*1e-3; a0=p['a_Li']; theta=p['theta']; m=p['model']; con=p['concentration']; pot=p['mode']=='potentiostatic'
    j0=p['j0_mAcm3']/1000
    def unit(eta,a):return ciet.rates(T,eta,theta,a,p['lambda_eV'],p['w_ads_eV'],p['barrier_eV'],1.,m,p['alpha'])
    if m in ('ECIT','ICET'):
        scale=j0/float(unit(0.,a0)[0]) if p['scale_mode']=='matched' else p['scale_Acm3']; j0=float(unit(0.,a0)[0])*scale
    else:scale=j0
    def rate(eta,a):
        # clipping only guards trial iterates; accepted solutions checked separately.
        eta=np.clip(eta,-1.,1.)
        if m in ('ECIT','ICET'):return scale*unit(eta,a)[2]
        if m=='BV':return j0*(a/a0)**(1-p['alpha'])*(np.exp((1-p['alpha'])*eta/vt)-np.exp(-p['alpha']*eta/vt))
        return j0*(a/a0)**(1-p['alpha'])*eta/vt
    # dimensionless position; scaled current improves numerical conditioning.
    target=p['eta_mV']/1000 if pot else p['current_mAcm2']/1000
    Iref=max(j0*L,abs(target) if not pot else 0,1e-9)
    # y=[solid potential minus U_ref, electrolyte potential, ionic current/Iref, log(c/c0) (optional)]
    x=np.linspace(0,1,nodes); y=np.zeros((4 if con else 3,nodes)); prev=None
    for frac in np.linspace(0,1,9)[1:]:
        tar=target*frac
        def fun(u,y,par=None):
            J=(par[0]*Iref if pot else tar); il=y[2]*Iref; is_=-J-il
            logc=np.clip(y[3],-25,10) if con else np.zeros_like(il); a=a0*np.exp(logc)
            eta=y[0]-y[1]-vt*logc
            j=rate(eta,a)
            if con:
                dl=-L*(1-p['tplus'])*il/(F*D*c0*np.exp(logc)); dphi=-L*il/k+2*vt*(1-p['tplus'])*p['chi']*dl
                return np.vstack((-L*is_/sig,dphi,L*j/Iref,dl))
            return np.vstack((-L*is_/sig,-L*il/k,L*j/Iref))
        def bc(ya,yb,par=None):
            J=(par[0]*Iref if pot else tar); v=[ya[1],ya[2]+J/Iref,yb[2]]
            if pot:v.append(yb[0]-tar)
            if con:v.append(ya[3])
            return np.asarray(v)
        if prev is None:
            J= float(rate(tar,a0))*L if pot else tar
            y[0]=tar if pot else vt*tar/max(j0*L,1e-20);y[2]=-J/Iref*(1-x)
            par=np.array([J/Iref])
        else:
            y=prev.sol(x);par=prev.p if pot else None
        r=solve_bvp(fun,bc,x,y,p=par if pot else None,tol=tol,max_nodes=4000)
        if not r.success or not np.isfinite(r.y).all():raise ValueError('No converged solution. Current may exceed kinetic/diffusion limit; reduce current/overpotential or check transport inputs. No extrapolated result returned.')
        prev=r
    x=np.linspace(0,1,401);y=r.sol(x);J=float(r.p[0]*Iref if pot else target); il=y[2]*Iref;is_=-J-il;logc=y[3] if con else np.zeros_like(x);a=a0*np.exp(logc);eta=y[0]-y[1]-vt*logc;j=rate(eta,a)
    if np.max(abs(eta))>=.999 or np.min(logc)<-24 or np.max(logc)>9:raise ValueError('Solution outside numerical/physical concentration or overpotential range.')
    integrated=float(L*simpson(j,x=x));err=abs(integrated-J)/max(abs(J),1e-10)
    if err>2e-4:raise ValueError('Current conservation check failed; no result returned.')
    terminal=float(y[0,-1]); mean=J/L; peak=float(np.max(abs(j))); local0=float(rate(terminal,a0)); uniform=local0*L
    ohm_ion=float(L*simpson(il**2/k,x=x));ohm_s=float(L*simpson(is_**2/sig,x=x)); activation=float(L*simpson(j*eta,x=x)); power=J*terminal
    normal=float(np.mean(abs(eta+vt*np.log(np.clip(unit(0.,a)[3],1e-300,1)/theta))>=p['lambda_eV'])) if m=='ECIT' else 0.
    warnings=[]
    if normal>0:warnings.append('ECIT formal overpotential leaves normal-regime screen at some positions. Do not use as quantitative prediction.')
    if np.min(np.exp(logc))<.5 or np.max(np.exp(logc))>1.5:warnings.append('Large salt concentration change: constant transport coefficients / ideal activity may be invalid.')
    if np.max(abs(eta))>.15:warnings.append('Local |eta| exceeds 150 mV; independently check reaction-law validity and side reactions.')
    # Capacity used only as a local frozen-state charge budget, not an integrated discharge model.
    dt=.001*3.6*p['capacity_mAhcm3']/peak if peak>0 else None
    salt_time=L**2/(D/p['porosity']) if con else None
    if con and dt is not None and salt_time>dt:warnings.append('Salt diffusion time exceeds local 0.1% capacity-change budget: frozen-state quasi-steady concentration profile may not be reachable in a pulse.')
    if not con and abs(power-activation-ohm_ion-ohm_s)>max(1e-10,abs(power)*3e-4):raise ValueError('Energy balance check failed.')
    summary=dict(model=m,mode=p['mode'],concentration_model=con,terminal_eta_mV=terminal*1000,current_mAcm2=J*1000,current_mA=J*1000*p['area_cm2'],Rion_ohm=L/(k*p['area_cm2']),Rsolid_ohm=L/(sig*p['area_cm2']),equilibrium_j0_mAcm3=j0*1000,reference_scale_Acm3=scale if m in ('ECIT','ICET') else None,uniform_reaction_current_mAcm2=uniform*1000,effectiveness_vs_uniform=J/uniform if abs(uniform)>1e-12 else None,peak_to_mean=peak/abs(mean) if abs(mean)>1e-12 else None,ionic_loss_mWcm2=ohm_ion*1000,electronic_loss_mWcm2=ohm_s*1000,activation_loss_mWcm2=activation*1000,minimum_c_M=float(np.min(np.exp(logc))*p['c0_M']),maximum_c_M=float(np.max(np.exp(logc))*p['c0_M']),current_balance_relative=err,power_balance_relative=abs(power-activation-ohm_ion-ohm_s)/max(abs(power),1e-12) if not con else None,normal_ECIT_outside_fraction=normal if m=='ECIT' else None,local_0p1percent_capacity_time_s=dt,salt_diffusion_timescale_s=salt_time,solver_nodes=len(r.x))
    df=pd.DataFrame(dict(depth_um=x*p['thickness_um'],relative_depth=x,eta_mV=eta*1000,solid_minus_Uref_mV=y[0]*1000,electrolyte_potential_mV=y[1]*1000,ionic_current_mAcm2=il*1000,solid_current_mAcm2=is_*1000,reaction_mAcm3=j*1000,concentration_M=np.exp(logc)*p['c0_M'],activity=a))
    return summary,df,warnings

def analyze(req):
    p=parameters(req);s,d,w=solve(p);rows=[s];frames=[d.assign(thickness_um=p['thickness_um'])];sweep=req.get('sweep',False) is True
    if sweep:
        for thick in sorted(set([20.,50.,100.,150.,200.])-{p['thickness_um']}):
            pp=dict(p,thickness_um=thick)
            try:ss,dd,ww=solve(pp);rows.append(ss|{'thickness_um':thick});frames.append(dd.assign(thickness_um=thick));w.extend(f'{thick:g} um: {v}' for v in ww)
            except ValueError as e:w.append(f'{thick:g} um excluded: {e}')
    rows[0]['thickness_um']=p['thickness_um']; tab=pd.DataFrame(rows).sort_values('thickness_um')
    fig,ax=plt.subplots(figsize=(7.4,4.1));ax.plot(d.depth_um,d.reaction_mAcm3);ax.set(xlabel='Depth (um): separator to collector',ylabel='Volumetric reaction (mA/cm³)');ax.grid(alpha=.2);fig.tight_layout();plots={'Reaction distribution':core.fig_png(fig)}
    fig,ax=plt.subplots(figsize=(7.4,4.1));ax.plot(d.depth_um,d.ionic_current_mAcm2,label='Ionic');ax.plot(d.depth_um,d.solid_current_mAcm2,label='Electronic');ax.plot(d.depth_um,d.ionic_current_mAcm2+d.solid_current_mAcm2,'--',label='Total');ax.set(xlabel='Depth (um)',ylabel='Signed current density (mA/cm²)');ax.legend();fig.tight_layout();plots['Current conservation']=core.fig_png(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.1));ax.plot(d.depth_um,d.eta_mV,label='Local eta');ax.plot(d.depth_um,d.electrolyte_potential_mV,label='Electrolyte potential');ax.plot(d.depth_um,d.solid_minus_Uref_mV,label='Solid potential − Uref');ax.set(xlabel='Depth (um)',ylabel='Potential (mV)');ax.legend();fig.tight_layout();plots['Potential distribution']=core.fig_png(fig)
    if p['concentration']:
        fig,ax=plt.subplots(figsize=(7.4,4.1));ax.plot(d.depth_um,d.concentration_M);ax.set(xlabel='Depth (um)',ylabel='Electrolyte concentration (mol/L)');fig.tight_layout();plots['Quasi-steady salt concentration']=core.fig_png(fig)
    if sweep:
        fig,ax=plt.subplots(figsize=(7.4,4.1));key='current_mAcm2' if p['mode']=='potentiostatic' else 'terminal_eta_mV';ax.plot(tab.thickness_um,tab[key],'o-');ax.set(xlabel='Coating thickness (um)',ylabel='Current (mA/cm²)' if p['mode']=='potentiostatic' else 'Terminal overpotential (mV)');fig.tight_layout();plots['Thickness sweep (fixed applied eta or areal current)']=core.fig_png(fig)
    return dict(rows=[s],sweep=tab.to_dict('records') if sweep else [],plots=plots,downloads={'porous_summary.csv':tab.to_csv(index=False),'porous_profiles.csv':pd.concat(frames,ignore_index=True).to_csv(index=False),'porous_inputs.csv':pd.DataFrame([p]).to_csv(index=False)},warnings=list(dict.fromkeys(w)),notes='Frozen-state single electrode; uniform solid Li fraction; no solid diffusion, separator, counter electrode, double-layer, heat or cycling. Optional steady ideal salt diffusion uses a fixed separator reservoir and constant coefficients. Matched j0 compares shapes at equal equilibrium slope; reference scale is volumetric and must be independently calibrated. All inputs are examples until measured.')
