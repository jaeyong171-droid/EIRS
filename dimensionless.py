"""Dimensionless initial-state groups and similarity tests. cm, A, V, mol, s.
Constant-property EIRS; not a universal capacity criterion."""
import argparse, copy, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import porous, fullcell, ciet
F=fullcell.F

def groups(req):
    p=fullcell.config(req); T=p['T_C']+273.15; vt=ciet.KB*T
    J=abs(p['current_mAcm2'])*.001; t=p['duration_s']; c0=p['c0_M']*.001
    total=sum(p[s]['thickness_um'] for s in ('negative','positive'))+p['separator_um']; rows=[]
    for side in ('negative','separator','positive'):
        sep=side=='separator'; e=p[side] if not sep else None
        L=(p['separator_um'] if sep else e['thickness_um'])*1e-4
        eps=p['separator_porosity'] if sep else e['porosity']; tau=p['separator_tortuosity'] if sep else e['tortuosity']
        k=p['kappa_mScm']*.001*eps/tau; D=p['D_bulk_cm2s']*eps/tau
        row=dict(region=side,L_um=L*1e4,length_fraction=L*1e4/total,porosity=eps,tortuosity=tau,k_eff_mScm=k*1000,D_eff_cm2s=D,Pi_ohm=J*L/(k*vt),Pi_salt=(1-p['tplus'])*J*L/(F*D*c0),Fo_e=D*t/(eps*L**2),salt_source=0. if sep else (1-p['tplus'])*J*t/(F*eps*c0*L),tplus=p['tplus'],chi=p['chi'])
        if not sep:
            j0=e['j0_mAcm3']*.001
            if e['model'] in ('ECIT','ICET') and e['scale_mode']=='reference':j0=float(ciet.rates(T,0,e['theta'],e['a_Li'],e['lambda_eV'],e['w_ads_eV'],e['barrier_eV'],e['scale_Acm3'],e['model'],e['alpha'])[0])
            q=e['capacity_mAhcm3']*3.6; R=e['radius_um']*1e-4; sig=e['sigma_Scm']
            row.update(model=e['model'],j0_actual_mAcm3=j0*1000,Phi_ion=np.sqrt(j0*L**2/(k*vt)),Phi_both=np.sqrt(j0*L**2*(1/k+1/sig)/vt),Pi_kin=J/(j0*L),Pi_electronic=J*L/(sig*vt),sigma_over_k=sig/k,Fo_s=e['Ds_cm2s']*t/R**2,stoich_demand=J*t/(q*L),solid_surface_demand=J*R**2/(q*L*e['Ds_cm2s']),theta0=e['theta'],alpha=e['alpha'],a_Li=e['a_Li'],lambda_over_kBT=e['lambda_eV']/vt if e['model']=='ECIT' else np.nan,w_over_kBT=e['w_ads_eV']/vt if e['model'] in ('ECIT','ICET') else np.nan,barrier_over_kBT=e['barrier_eV']/vt if e['model'] in ('ECIT','ICET') else np.nan,scale_mode=e['scale_mode'])
        rows.append(row)
    return pd.DataFrame(rows)

def effectiveness(phi):
    p=np.asarray(phi,dtype=float)
    if np.any(p<0) or not np.isfinite(p).all():raise ValueError('Nonnegative finite Phi required')
    return np.divide(np.tanh(p),p,out=np.ones_like(p),where=p!=0)

def linear_requirement(j0,L,eps,tau,T_C,target):
    if not np.isfinite([j0,L,eps,tau,T_C,target]).all() or min(j0,L,eps,tau)<=0 or eps>=1 or T_C<=-273.15 or not .01<target<.99999:raise ValueError('Invalid inputs')
    phi=brentq(lambda x:float(effectiveness(x))-target,1e-8,200); vt=ciet.KB*(T_C+273.15)
    k=j0*.001*(L*1e-4)**2/(vt*phi**2)
    return dict(target_effectiveness=target,Phi_max=phi,k_eff_min_mScm=k*1000,k_bulk_min_mScm=k*tau/eps*1000)

def frozen_case(phi,model='Linear',eta=1.,L=70.,lam=.25,kappa=9.):
    p=porous.parameters(dict(model=model,eta_mV=eta,thickness_um=L,lambda_eV=lam,kappa_mScm=kappa,sigma_Scm=1e5,concentration=False,scale_mode='matched',w_ads_eV=0,theta=.5,a_Li=1))
    vt=ciet.KB*(p['T_C']+273.15);k=kappa*.001*p['porosity']/p['tortuosity'];p['j0_mAcm3']=phi**2*k*vt/(L*1e-4)**2*1000
    s,d,w=porous.solve(porous.parameters(p))
    return dict(phi=phi,model=model,eta_mV=eta,lambda_eV=lam,L_um=L,kappa_mScm=kappa,j0_mAcm3=p['j0_mAcm3'],eff=s['effectiveness_vs_uniform'],linear_eff=float(effectiveness(phi)),peak_to_mean=s['peak_to_mean'],current_mAcm2=s['current_mAcm2'],normal_outside_fraction=s['normal_ECIT_outside_fraction'],warnings='; '.join(w))

def check(test,case,error,tol):return dict(test=test,case=case,error=error,tolerance=tol,status='pass' if error<=tol else 'fail')

def frozen_audit():
    rows=[]; checks=[]
    for phi in [.15,.5,1.,2.,4.]:
        a=frozen_case(phi);b=frozen_case(phi,L=140,kappa=6);rows += [a,b]
        checks += [check('linear_analytic',str(phi),abs(a['eff']-a['linear_eff']),2e-5),check('frozen_similarity',str(phi),abs(a['eff']-b['eff']),2e-5)]
        for model,lam in [('BV',.25),('ECIT',.25),('ECIT',.6)]:
            for eta in [1,50,100]:rows.append(frozen_case(phi,model,eta,lam=lam))
    return pd.DataFrame(rows),pd.DataFrame(checks)

def scaled_config(a,l=2.,h=2.,r=1.5):
    p=copy.deepcopy(a);p['separator_um']*=l;p['duration_s']*=h;p['dt_s']*=h;p['current_mAcm2']*=l/h
    for key in ['kappa_mScm','D_bulk_cm2s']:p[key]*=l*l/h
    for side in ('negative','positive'):
        e=p[side];e['thickness_um']*=l;e['radius_um']*=r;e['Ds_cm2s']*=r*r/h;e['sigma_Scm']*=l*l/h;e['j0_mAcm3']/=h
        if 'scale_Acm3' in e:e['scale_Acm3']/=h
    return p

def similarity(model='BV'):
    a=fullcell.defaults();a.update(duration_s=120,dt_s=5,nx=8,nr=8,ns=4,V_min=1,V_max=5)
    for side in ('negative','positive'):a[side].update(model=model,lambda_eV=.6,w_ads_eV=0,barrier_eV=.05,scale_mode='matched')
    b=scaled_config(a);ga,gb=groups(a),groups(b);sa,da,pa,ra,wa=fullcell.solve(a);sb,db,pb,rb,wb=fullcell.solve(b)
    if sa['stop_reason']!='duration reached' or sb['stop_reason']!='duration reached' or len(da)!=len(db):raise RuntimeError('Similarity runs incomplete')
    numeric=['Pi_ohm','Pi_salt','Fo_e','salt_source','Phi_ion','Phi_both','Pi_kin','Pi_electronic','sigma_over_k','Fo_s','stoich_demand','solid_surface_demand','length_fraction']
    ge=float(np.nanmax(abs(ga[numeric].to_numpy()-gb[numeric].to_numpy())/np.maximum(1,abs(ga[numeric].to_numpy()))))
    curve=pd.DataFrame(dict(t_star=da.time_s/a['duration_s'],base_V=da.voltage_V,scaled_V=db.voltage_V,error_mV=(da.voltage_V-db.voltage_V)*1000))
    def total(p):return (p['separator_um']+sum(p[s]['thickness_um'] for s in ('negative','positive')))*1e-4
    profile=pd.DataFrame(dict(x_star=pa.x_um*1e-4/total(a),region=pa.region,base_salt=pa.salt_M,scaled_salt=pb.salt_M,base_theta=pa.surface_theta,scaled_theta=pb.surface_theta,base_jstar=pa.reaction_mAcm3*total(a)/a['current_mAcm2'],scaled_jstar=pb.reaction_mAcm3*total(b)/b['current_mAcm2']))
    errors=dict(groups=(ge,1e-10),voltage_mV=(float(abs(curve.error_mV).max()),1e-5),salt_M=(float(abs(profile.base_salt-profile.scaled_salt).max()),1e-8),theta=(float(abs(profile.base_theta-profile.scaled_theta).max()),1e-8),reaction_star=(float(abs(profile.base_jstar-profile.scaled_jstar).max()),1e-7),radial_theta=(float(abs(ra.theta-rb.theta).max()),1e-8))
    return dict(checks=pd.DataFrame([check('fullcell_similarity_'+k,model,*v) for k,v in errors.items()]),curve=curve,profile=profile,groups=pd.concat([ga.assign(case='base'),gb.assign(case='scaled')]),configs={'base':a,'scaled':b},warnings=wa+wb)

def audit(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);f,c=frozen_audit();f.to_csv(out/'frozen_results.csv',index=False);checks=[c]
    for model in ['BV','ECIT']:
        r=similarity(model);checks.append(r['checks'])
        for key in ('curve','profile','groups'):r[key].to_csv(out/f'{model}_{key}.csv',index=False)
        (out/f'{model}_configs.json').write_text(json.dumps(r['configs'],indent=2),encoding='utf8');(out/f'{model}_warnings.json').write_text(json.dumps(r['warnings'],indent=2),encoding='utf8')
    d=pd.concat(checks,ignore_index=True);d.to_csv(out/'checks.csv',index=False)
    pd.DataFrame([linear_requirement(100,70,.3,3,25,x) for x in [.8,.9,.95,.99]]).to_csv(out/'linear_requirements.csv',index=False)
    summary=dict(passed=int((d.status=='pass').sum()),total=len(d),note='Internal similarity, not independent physical validation. ECIT uses inherited erfc.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(d.to_string(index=False));print(summary)
    if summary['passed']!=summary['total']:raise SystemExit(1)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='verification/dimensionless_v014');args=parser.parse_args();audit(args.out)
