"""Portable, session-local research projects. No database or server-side file writes.
The original numerical engine is used without modification. Provenance is user-entered.
"""
import copy, datetime, hashlib, io, json, uuid, zipfile
import numpy as np
import pandas as pd
import fullcell

VERSION='0.15.3'
LIMIT=5_000_000
ELECTROLYTE=('c0_M','kappa_mScm','D_bulk_cm2s','tplus','chi')
KINETICS=('scale_mode','lambda_eV','w_ads_eV','barrier_eV','alpha','a_Li','scale_Acm3')
SOURCES=('Synthetic example','Assumed / literature estimate','Measured / user supplied','Fitted / user supplied','Derived / mixed provenance')

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def uid():return uuid.uuid4().hex

def dumps(p):return json.dumps(p,indent=2,ensure_ascii=False,allow_nan=False)
def digest(p):return hashlib.sha256(json.dumps(p,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def defaults(kind):
    p=fullcell.defaults()
    if kind=='electrolyte':return {k:p[k] for k in ELECTROLYTE}
    if kind not in ('positive','negative'):raise ValueError('Unknown profile type')
    return p[kind]|dict(zip(KINETICS,('matched',.25,-.015,.05,.5,1.,2.)))|{'ocp_csv':''}

def clean_profile(kind,values):
    d=defaults(kind)
    if not isinstance(values,dict) or set(values)-set(d):raise ValueError('Unknown profile fields')
    d.update(values);p=fullcell.defaults()
    if kind=='electrolyte':p.update(d)
    else:p[kind]=d
    q=fullcell.config(p)
    q=q if kind=='electrolyte' else q[kind]
    return {k:q[k] for k in d}

def new_project(name='Untitled research project',demo=True):
    p={'schema':1,'name':name,'created':now(),'profiles':[],'scenarios':[],'runs':[]}
    if demo:
        for kind,name in [('electrolyte','Example A · 9 mS/cm'),('electrolyte','Example B · 6 mS/cm'),('positive','Example positive'),('negative','Example negative')]:
            v=defaults(kind)
            if name.startswith('Example B'):v['kappa_mScm']=6.
            if kind in ('positive','negative'):v['model']='BV'
            add_profile(p,kind,name,v,SOURCES[0],25.,'Built-in hypothetical parameters; not measured.')
        for name,e in [('A · reference',p['profiles'][0]),('B · lower conductivity',p['profiles'][1])]:
            q=compose(e,p['profiles'][2],p['profiles'][3]);q.update(current_mAcm2=-1.5,duration_s=120,dt_s=5)
            add_scenario(p,name,q,[e,p['profiles'][2],p['profiles'][3]])
    return p

def label(s):
    if not isinstance(s,str) or not s.strip() or len(s)>160:raise ValueError('Name must contain 1–160 characters')
    return s.strip()

def add_profile(p,kind,name,values,source,temperature=None,notes=''):
    name=label(name)
    if len(p['profiles'])>=100:raise ValueError('Profile limit: 100; remove unused records first')
    if source not in SOURCES:raise ValueError('Select a provenance category')
    if temperature is not None and not np.isfinite(float(temperature)):raise ValueError('Invalid reference temperature')
    if not isinstance(notes,str) or len(notes)>4000:raise ValueError('Notes limit: 4000 characters')
    r=dict(id=uid(),kind=kind,name=name,values=clean_profile(kind,values),source=source,reference_T_C=None if temperature is None else float(temperature),notes=notes,created=now())
    p['profiles'].append(r);return r

def compose(e,positive,negative):
    if [x['kind'] for x in (e,positive,negative)]!=['electrolyte','positive','negative']:raise ValueError('Wrong profile type')
    p=fullcell.defaults();p.update(copy.deepcopy(e['values']));p['positive']=copy.deepcopy(positive['values']);p['negative']=copy.deepcopy(negative['values']);return p

def add_scenario(p,name,config,profiles=()):
    if len(p['scenarios'])>=100:raise ValueError('Scenario limit: 100; remove unused records first')
    name=label(name);fullcell.config(config);dumps(config)
    r=dict(id=uid(),name=name,config=copy.deepcopy(config),profiles=copy.deepcopy(list(profiles)),created=now(),config_sha256=digest(config))
    p['scenarios'].append(r);return r

def screen(config):
    q=fullcell.config(config)
    if q['duration_s']/q['dt_s']>600 or max(q['nx'],q['nr'])>24:raise ValueError('Interactive limit: ≤600 nominal steps and ≤24 electrode/radial cells')

def status(summary):
    s=summary['stop_reason']
    if s=='duration reached':return 'completed'
    if s in ('lower voltage cutoff','upper voltage cutoff','initial voltage outside cutoff'):return 'cutoff'
    return 'incomplete / model or numerical limit'

def record_run(p,scenario,result):
    if len(p['runs'])>=100:raise ValueError('Run limit: 100; archive and remove old runs first')
    s,d,pr,rad,w=result
    r=dict(id=uid(),created=now(),scenario=copy.deepcopy(scenario),engine_version=VERSION,summary={k:float(v) if isinstance(v,np.generic) else v for k,v in s.items()},warnings=list(w),status=status(s),history=d.to_csv(index=False),profile=pr.to_csv(index=False),radial=rad.to_csv(index=False))
    dumps(r);p['runs'].append(r);return r

def run(p,scenario):
    if len(p['runs'])>=100:raise ValueError('Run limit: 100; archive and remove old runs first')
    screen(scenario['config']);return record_run(p,scenario,fullcell.solve(scenario['config']))

def frame(r,key):return pd.read_csv(io.StringIO(r[key]))

def flatten(d,prefix=''):
    out={}
    for k,v in d.items():
        path=prefix+k
        if isinstance(v,dict):out.update(flatten(v,path+'.'))
        else:out[path]=v
    return out

def differences(a,b):
    a,b=flatten(a),flatten(b);rows=[]
    for k in sorted(set(a)|set(b)):
        if a.get(k)!=b.get(k):rows.append({'parameter':k,'A':str(a.get(k,'(default)')),'B':str(b.get(k,'(default)'))})
    return pd.DataFrame(rows,columns=['parameter','A','B'])

def compare(a,b):
    da,db=frame(a,'history'),frame(b,'history');ca,cb=a['scenario']['config'],b['scenario']['config'];qa,qb=fullcell.config(ca),fullcell.config(cb)
    same=all(qa[k]==qb[k] for k in ('T_C','current_mAcm2','duration_s','V_min','V_max'))
    t=float(min(da.time_s.max(),db.time_s.max()))
    vals=[float(np.interp(t,d.time_s,d.voltage_V)) for d in (da,db)]
    valid=all(r['status'] in ('completed','cutoff') and not any('outside normal-regime' in w for w in r['warnings']) for r in (a,b))
    result={'same_operating_conditions':same,'both_runs_completed_or_cutoff_and_no_ECIT_screen_warning':valid,'common_time_s':t,'A_voltage_V':vals[0],'B_voltage_V':vals[1],'B_minus_A_mV':(vals[1]-vals[0])*1000 if same and valid else None,'B_minus_A_window_capacity_mAhcm2':b['summary']['capacity_mAhcm2']-a['summary']['capacity_mAhcm2'] if same and valid else None,'final_spatial_comparison_same_time':abs(da.time_s.max()-db.time_s.max())<1e-7 and same and valid}
    return result,differences(ca,cb)

def load(raw):
    if len(raw)>LIMIT:raise ValueError('Project exceeds 5 MB; archive runs separately or remove runs before exporting')
    p=json.loads(raw,parse_constant=lambda s:(_ for _ in ()).throw(ValueError('Nonfinite JSON value')))
    if not isinstance(p,dict) or p.get('schema')!=1:raise ValueError('Unsupported project schema')
    label(p['name']);seen=set()
    for key in ('profiles','scenarios','runs'):
        if not isinstance(p[key],list) or len(p[key])>100:raise ValueError('Project supports ≤100 records per category')
        for r in p[key]:
            if not isinstance(r,dict) or not isinstance(r.get('id'),str) or r['id'] in seen:raise ValueError('Invalid or duplicate record id')
            seen.add(r['id'])
    def check_profile(r):
        label(r['name']);clean_profile(r['kind'],r['values'])
        if r['source'] not in SOURCES or not isinstance(r['notes'],str):raise ValueError('Invalid provenance')
        if r['reference_T_C'] is not None and not np.isfinite(float(r['reference_T_C'])):raise ValueError('Invalid reference temperature')
    def check_scenario(r):
        label(r['name']);fullcell.config(r['config'])
        if digest(r['config'])!=r['config_sha256']:raise ValueError('Scenario configuration hash mismatch')
        if not isinstance(r['profiles'],list) or (r['profiles'] and sorted(v['kind'] for v in r['profiles'])!=['electrolyte','negative','positive']):raise ValueError('Invalid scenario profile snapshots')
        for v in r['profiles']:check_profile(v)
    for r in p['profiles']:check_profile(r)
    for r in p['scenarios']:check_scenario(r)
    for r in p['runs']:
        check_scenario(r['scenario']);s=r['summary']
        if not isinstance(r.get('engine_version'),str) or not isinstance(r.get('created'),str):raise ValueError('Invalid run metadata')
        if not isinstance(r['warnings'],list) or not all(isinstance(w,str) for w in r['warnings']) or r['status']!=status(s):raise ValueError('Invalid run status')
        for k in ('final_voltage_V','elapsed_s','capacity_mAhcm2'):
            if not np.isfinite(float(s[k])):raise ValueError('Invalid run summary')
        for key,cols in [('history',['time_s','voltage_V','capacity_mAhcm2']),('profile',['x_um','salt_M','reaction_mAcm3','surface_theta']),('radial',['x_um','r_um','theta'])]:
            d=frame(r,key)
            if d.empty or not set(cols)<=set(d.columns):raise ValueError('Invalid '+key+' table')
            if key=='history' and (not np.isfinite(d[cols].to_numpy(float)).all() or np.any(np.diff(d.time_s)<=0) or abs(d.time_s.iloc[-1]-s['elapsed_s'])>1e-7):raise ValueError('Invalid history time series')
    dumps(p);return p

def report(p,runs):
    lines=['# '+p['name'],'','Generated: '+now(),'','Research screening only. User-entered provenance is not independently verified. Imported outputs are not recomputed. Constant-current isothermal model; no degradation, safety, or side-reaction prediction. Capacity is the transferred charge within the simulated window.','']
    for r in runs:
        s=r['summary'];sc=r['scenario'];lines.extend(['## '+sc['name'],'','- Run ID: '+r['id'],'- Engine: '+r['engine_version'],'- Config SHA-256: '+sc['config_sha256'],'- Status: '+r['status']+' / '+s['stop_reason'],f"- Final voltage: {s['final_voltage_V']:.6f} V",f"- Elapsed: {s['elapsed_s']:.6g} s",f"- Window capacity: {s['capacity_mAhcm2']:.6g} mAh/cm²",'- Warnings: '+('; '.join(r['warnings']) or 'None emitted (not evidence of validity)'),'','### Parameter provenance',''])
        if not sc['profiles']:lines.append('Unlinked configuration; provenance not registered.')
        for x in sc['profiles']:lines.append(f"- {x['kind']}: {x['name']} | {x['source']} | reference T: {x['reference_T_C']} °C | {x['notes']}")
        if sc['profiles']:
            bykind={x['kind']:x for x in sc['profiles']};base=compose(bykind['electrolyte'],bykind['positive'],bykind['negative']);delta=differences(base,sc['config'])
            lines+=['','Overrides relative to library snapshots (including operating settings): '+(', '.join(delta.parameter.tolist()) or 'none')+'.']
        lines+=['','Exact inputs and raw CSV outputs accompany this report.','']
    if len(runs)==2:
        c,d=compare(*runs);lines+=['## A/B comparison','','Common-time voltage and window capacity differences are reported only for matched operation and runs passing the basic status screen. Different end times are not matched spatial states. This is not causal attribution.','', '```json',dumps(c),'```','', 'See parameter_differences.csv for changed inputs.','']
    return '\n'.join(lines)

def bundle(p,runs):
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('report.md',report(p,runs));z.writestr('project.json',dumps(p))
        for i,r in enumerate(runs):
            prefix=f'run_{i+1}/';z.writestr(prefix+'config.json',dumps(r['scenario']['config']));z.writestr(prefix+'metadata.json',dumps({k:v for k,v in r.items() if k not in ('history','profile','radial')}))
            for k in ('history','profile','radial'):z.writestr(prefix+k+'.csv',r[k])
        if len(runs)==2:
            c,d=compare(*runs);z.writestr('comparison.json',dumps(c));z.writestr('parameter_differences.csv',d.to_csv(index=False))
    return out.getvalue()
