"""Independent BV-DFN benchmark; PyBaMM optional, never replaced by a mock."""
import argparse,json,platform,time,importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd
import fullcell
TARGET='25.10.1'
F=fullcell.F
LIMITS=dict(voltage_rmse_mV=2.,voltage_max_mV=5.,salt_max_M=.02,surface_theta_max=.01,reaction_relative_rmse=.05)
CASES={'rest':0,'charge':1,'discharge':-1,'higher_current':3}

def scenario(name='charge'):
    p=fullcell.defaults();p.update(current_mAcm2=CASES[name],duration_s=120,dt_s=5,nx=12,nr=12,ns=6)
    for side in ('negative','positive'):p[side].update(model='BV',alpha=.5,scale_mode='matched',a_Li=1.)
    return p

def mapping(req):
    p=fullcell.config(req);T=p['T_C']+273.15;c0=p['c0_M']*1000
    if p['duration_s']>600 or max(p['nx'],p['nr'])>24 or p['duration_s']/p['dt_s']>300:raise ValueError('Benchmark limits: 600 s, 24 cells, 300 steps')
    def exponent(e,t):return float(np.log(e/t)/np.log(e))
    v={'Electrode height [m]':.01,'Electrode width [m]':.01,'Number of electrodes connected in parallel to make a cell':1,'Number of cells connected in series to make a battery':1,'Current function [A]':-p['current_mAcm2']*.001,'Contact resistance [Ohm]':0.,'Initial temperature [K]':T,'Ambient temperature [K]':T,'Reference temperature [K]':T,'Initial concentration in electrolyte [mol.m-3]':c0,'Electrolyte conductivity [S.m-1]':p['kappa_mScm']*.1,'Electrolyte diffusivity [m2.s-1]':p['D_bulk_cm2s']*1e-4,'Cation transference number':p['tplus'],'Thermodynamic factor':p['chi'],'Lower voltage cut-off [V]':p['V_min'],'Upper voltage cut-off [V]':p['V_max'],'Separator thickness [m]':p['separator_um']*1e-6,'Separator porosity':p['separator_porosity'],'Separator Bruggeman coefficient (electrolyte)':exponent(p['separator_porosity'],p['separator_tortuosity'])}
    rows=[]
    for side in ('negative','positive'):
        e=p[side];s=side.capitalize();eps=e['porosity']
        if e['model']!='BV' or e['alpha']!=.5 or e['ocp_table'] is not None or e['scale_mode']!='matched':raise ValueError('Only symmetric BV, linear OCP and matched j0 in v0.12')
        am=.95*(1-eps);R=e['radius_um']*1e-6;a=3*am/R;cm=e['capacity_mAhcm3']*3.6e6/(F*am);j0=e['j0_mAcm3']*1000/a
        v.update({f'{s} electrode thickness [m]':e['thickness_um']*1e-6,f'{s} electrode porosity':eps,f'{s} electrode active material volume fraction':am,f'{s} electrode Bruggeman coefficient (electrolyte)':exponent(eps,e['tortuosity']),f'{s} electrode Bruggeman coefficient (electrode)':0.,f'{s} electrode conductivity [S.m-1]':e['sigma_Scm']*100,f'{s} particle radius [m]':R,f'{s} particle diffusivity [m2.s-1]':e['Ds_cm2s']*1e-4,f'Maximum concentration in {side} electrode [mol.m-3]':cm,f'Initial concentration in {side} electrode [mol.m-3]':e['theta']*cm,f'{s} electrode OCP entropic change [V.K-1]':0.,f'{s} electrode charge transfer coefficient':.5})
        rows.append(dict(side=side,active_fraction_assumed=am,area_density_m_inv=a,cmax_mol_m3=cm,surface_j0_A_m2=j0,volumetric_j0_A_m3=a*j0,capacity_mAh_cm3=F*am*cm/3.6e6,transport_efficiency=eps/e['tortuosity'],theta_initial=e['theta'],U_ref_V=e['U_ref_V'],U_slope_V=e['U_slope_V'],salt_ref_mol_m3=c0))
    v['Nominal cell capacity [A.h]']=min(p[s]['capacity_mAhcm3']*p[s]['thickness_um']*1e-4 for s in ('negative','positive'))/1000
    return p,v,rows

def make_j0(j0,c0,theta0):
    def fn(c_e,c_s_surf,c_s_max,T):
        theta=c_s_surf/c_s_max
        return j0*(c_e/c0)**.5*(theta/theta0)**.5*(1-theta)/(1-theta0)
    return fn

def make_ocp(u,slope,theta0):return lambda theta:u+slope*(theta-theta0)

def versions():
    out={'python':platform.python_version()}
    for pkg in ('numpy','scipy','pandas','pybamm','pybammsolvers'):
        try:out[pkg]=md.version(pkg)
        except md.PackageNotFoundError:out[pkg]='not installed'
    return out

def external(req,mesh_factor=2):
    import pybamm
    if pybamm.__version__!=TARGET:raise RuntimeError(f'Expected PyBaMM {TARGET}; got {pybamm.__version__}')
    p,v,rows=mapping(req)
    for r in rows:
        s=r['side'].capitalize();v[f'{s} electrode OCP [V]']=make_ocp(r['U_ref_V'],r['U_slope_V'],r['theta_initial']);v[f'{s} electrode exchange-current density [A.m-2]']=make_j0(r['surface_j0_A_m2'],r['salt_ref_mol_m3'],r['theta_initial'])
    params=pybamm.ParameterValues('Chen2020');params.update(v,check_already_exists=True)
    model=pybamm.lithium_ion.DFN(options={'intercalation kinetics':'symmetric Butler-Volmer','thermal':'isothermal','SEI':'none','lithium plating':'none','contact resistance':'false'})
    mesh={k:n*mesh_factor for k,n in dict(x_n=p['nx'],x_s=p['ns'],x_p=p['nx'],r_n=p['nr'],r_p=p['nr']).items()}
    sim=pybamm.Simulation(model,parameter_values=params,var_pts=mesh,solver=pybamm.IDAKLUSolver(rtol=1e-8,atol=1e-9))
    return sim.solve(t_eval=np.linspace(0,p['duration_s'],int(np.ceil(p['duration_s']/p['dt_s']))+1))

def compare(req,mesh_factor=2):
    p,_,rows=mapping(req);start=time.perf_counter();s,d,pr,rad,w=fullcell.solve(req)
    result=dict(summary=dict(status='external_not_run',versions=versions(),EIRS_seconds=time.perf_counter()-start,EIRS_conservation=s,thresholds=LIMITS,config=req,warnings=w),history=d,profile=pr,mapping=pd.DataFrame(rows))
    try:
        start=time.perf_counter();sol=external(req,mesh_factor);elapsed=time.perf_counter()-start
        end=min(float(sol.t[-1]),float(d.time_s.iloc[-1]));curve=d[d.time_s<=end+1e-9][['time_s','voltage_V']].rename(columns={'voltage_V':'EIRS_V'}).copy()
        curve['PyBaMM_V']=np.asarray(sol['Voltage [V]'](t=curve.time_s.to_numpy())).reshape(-1);curve['error_mV']=1000*(curve.EIRS_V-curve.PyBaMM_V);result['curve']=curve
        err=curve.loc[curve.time_s>0,'error_mV'].to_numpy();m=dict(voltage_rmse_mV=float(np.sqrt(np.mean(err**2))) if len(err) else None,voltage_max_mV=float(np.max(abs(err))) if len(err) else None,initial_error_mV=float(curve.error_mV.iloc[0]))
        same=abs(float(sol.t[-1])-float(d.time_s.iloc[-1]))<1e-5 and abs(end-p['duration_s'])<1e-5 and s['stop_reason']=='duration reached'
        if same:
            pr=pr.copy();pr['PyBaMM_salt_M']=np.asarray(sol['Electrolyte concentration [mol.m-3]'](t=end,x=pr.x_um.to_numpy()*1e-6)).reshape(-1)/1000
            pr['PyBaMM_surface_theta']=np.nan;pr['PyBaMM_reaction_mAcm3']=0.
            for r in rows:
                side=r['side'];sel=pr.region==side;x=pr.loc[sel,'x_um'].to_numpy()*1e-6;cap=side.capitalize()
                pr.loc[sel,'PyBaMM_surface_theta']=np.asarray(sol[f'{cap} particle surface concentration [mol.m-3]'](t=end,x=x)).reshape(-1)/r['cmax_mol_m3']
                pr.loc[sel,'PyBaMM_reaction_mAcm3']=np.asarray(sol[f'{cap} electrode volumetric interfacial current density [A.m-3]'](t=end,x=x)).reshape(-1)/1000
            m['salt_max_M']=float(np.max(abs(pr.salt_M-pr.PyBaMM_salt_M)));m['surface_theta_max']=float(np.nanmax(abs(pr.surface_theta-pr.PyBaMM_surface_theta)))
            a=pr.region!='separator';diff=pr.loc[a,'reaction_mAcm3']-pr.loc[a,'PyBaMM_reaction_mAcm3'];scale=np.sqrt(np.mean(pr.loc[a,'PyBaMM_reaction_mAcm3']**2));m['reaction_relative_rmse']=float(np.sqrt(np.mean(diff**2))/scale) if scale>1e-8 else None
            result['profile']=pr
        required=[k for k in LIMITS if not (k=='reaction_relative_rmse' and p['current_mAcm2']==0)]
        valid=same and all(m.get(k) is not None and np.isfinite(m[k]) for k in required)
        result['summary'].update(status='screen_pass' if valid and all(m[k]<=LIMITS[k] for k in required) else 'screen_fail' if valid else 'incomplete_comparison',metrics={k:v if v is None or np.isfinite(v) else None for k,v in m.items()},PyBaMM_seconds=elapsed,PyBaMM_termination=str(sol.termination),common_end_s=end,external_mesh_factor=mesh_factor,matched_final_profiles=same)
    except Exception as e:result['summary'].update(status='external_not_run' if isinstance(e,ModuleNotFoundError) and e.name=='pybamm' else 'external_or_adapter_error',error=f'{type(e).__name__}: {e}')
    return result

def local_checks():
    rows=[]
    for name in CASES:
        req=scenario(name);s,d,pr,_,_=fullcell.solve(req);p=fullcell.config(req);t=d.time_s.iloc[-1];J=p['current_mAcm2']*.001
        errors=[]
        for side,sign in [('negative',1),('positive',-1)]:
            e=p[side];expected=e['theta']+sign*J*t/(e['capacity_mAhcm3']*3.6*e['thickness_um']*1e-4);errors.append(abs(d[f'theta_{side}'].iloc[-1]-expected))
        salt0=p['c0_M']*.001*sum(e*l*1e-4 for e,l in [(p['negative']['porosity'],p['negative']['thickness_um']),(p['separator_porosity'],p['separator_um']),(p['positive']['porosity'],p['positive']['thickness_um'])]);salt=s['max_salt_balance_molcm2']/salt0;cur=float(np.max(abs(pr.ionic_mAcm2+pr.electronic_mAcm2+p['current_mAcm2'])))
        ok=s['stop_reason']=='duration reached' and max(errors)<1e-8 and salt<1e-8 and cur<1e-8 and (name!='rest' or abs(s['final_voltage_V']-3.7)<1e-9)
        rows.append(dict(case=name,final_V=s['final_voltage_V'],theta_analytic_error=max(errors),salt_relative_error=salt,current_error_mAcm2=cur,status='pass' if ok else 'fail'))
    return pd.DataFrame(rows)

def convergence():
    rows=[]
    for axis,values in [('space',[6,12,24]),('time',[20,10,5,2.5])]:
        for value in values:
            req=scenario();req.update(nx=24,nr=24,ns=12,dt_s=2.5)
            if axis=='space':req.update(nx=value,nr=value,ns=value//2)
            else:req['dt_s']=value
            s,*_=fullcell.solve(req);rows.append(dict(axis=axis,value=value,voltage_V=s['final_voltage_V'],elapsed_s=s['elapsed_s'],stop=s['stop_reason']))
    d=pd.DataFrame(rows);d['delta_from_finest_mV']=d.groupby('axis').voltage_V.transform(lambda a:1000*abs(a-a.iloc[-1]));return d

def save(r,path):
    path.mkdir(parents=True,exist_ok=True)
    for k,v in r.items():
        if isinstance(v,pd.DataFrame):v.to_csv(path/(k+'.csv'),index=False)
    (path/'summary.json').write_text(json.dumps(r['summary'],indent=2,allow_nan=False),encoding='utf8')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--case',choices=[*CASES,'all'],default='all');ap.add_argument('--out',default='results/benchmark');ap.add_argument('--local-only',action='store_true');ap.add_argument('--convergence',action='store_true');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    d=local_checks();d.to_csv(out/'local_checks.csv',index=False);print(d.to_string(index=False));ok=(d.status=='pass').all()
    if a.convergence:
        d=convergence();d.to_csv(out/'convergence.csv',index=False);print(d.to_string(index=False))
    if a.local_only:return 0 if ok else 1
    for n in CASES if a.case=='all' else [a.case]:
        r=compare(scenario(n));save(r,out/n);print(n,r['summary']['status'],r['summary'].get('error',''));ok=ok and r['summary']['status']=='screen_pass'
    return 0 if ok else 2
if __name__=='__main__':raise SystemExit(main())
