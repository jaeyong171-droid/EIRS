import copy,io,json,zipfile
import workspace as w
import fullcell
import dimensionless
import numpy as np

def check(name,cond):
    assert cond,name
    print(name+' PASS')
def reject(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError):print(name+' PASS');return
    raise AssertionError(name)

p=w.new_project();check('Demo library and two scenarios',len(p['profiles'])==4 and len(p['scenarios'])==2)
a,b=[w.run(p,r) for r in p['scenarios']];check('Two actual BV full-cell runs',all(r['status']=='completed' for r in (a,b)))
c,d=w.compare(a,b);check('Single changed property',list(d.parameter)==['kappa_mScm']);check('Matched-time voltage and capacity',c['common_time_s']==120 and abs(c['B_minus_A_mV']+4.351071897727099)<1e-5 and abs(c['B_minus_A_window_capacity_mAhcm2'])<1e-12)
check('Snapshot independent of library',a['scenario']['profiles'][0]['values']['kappa_mScm']==9)
p['profiles'][0]['values']['kappa_mScm']=12
check('Library edit does not alter prior run',a['scenario']['config']['kappa_mScm']==9 and a['scenario']['profiles'][0]['values']['kappa_mScm']==9)
check('Project lossless JSON round-trip',w.load(w.dumps(p).encode())==p)
with zipfile.ZipFile(io.BytesIO(w.bundle(p,[a,b]))) as z:
    check('Report archive integrity',z.testzip() is None and {'report.md','comparison.json','parameter_differences.csv','run_1/config.json','run_2/radial.csv'}<=set(z.namelist()))
    check('Exported exact config',json.loads(z.read('run_1/config.json'))==a['scenario']['config'])
    check('Report provenance',b'Synthetic example' in z.read('report.md'))
q=copy.deepcopy(p);q['scenarios'][0]['config']['kappa_mScm']=50
reject('Modified scenario checksum rejected',lambda:w.load(w.dumps(q).encode()))
reject('Invalid material property rejected',lambda:w.add_profile(p,'electrolyte','bad',{'kappa_mScm':-1},w.SOURCES[0]))
reject('Nonfinite project rejected',lambda:w.load(b'{"schema":1,"name":NaN}'))
q=copy.deepcopy(a['scenario']['config']);q['V_min']=3.58
cut=w.run(p,w.add_scenario(p,'Cutoff example',q));check('Real early cutoff distinguished',cut['status']=='cutoff' and cut['summary']['elapsed_s']<120)
c,_=w.compare(a,cut);check('Different cutoff: quantitative deltas withheld',not c['same_operating_conditions'] and c['B_minus_A_mV'] is None and not c['final_spatial_comparison_same_time'])
# Same operating conditions, different kinetics: cut-off vs completed.
q=copy.deepcopy(a['scenario']['config']);q['V_min']=3.5;q['positive']['j0_mAcm3']=20
slow=w.run(p,w.add_scenario(p,'Slow reaction',q));q2=copy.deepcopy(q);q2['positive']['j0_mAcm3']=100
fast=w.run(p,w.add_scenario(p,'Fast reaction',q2));c,_=w.compare(fast,slow)
check('Matched conditions with different end times',c['same_operating_conditions'] and not c['final_spatial_comparison_same_time'] and c['common_time_s']==min(fast['summary']['elapsed_s'],slow['summary']['elapsed_s']))
# Synthetic failed run record for comparison classification only (not solver outcome)
f=copy.deepcopy(a);f['status']='incomplete / model or numerical limit';f['summary']['stop_reason']='last valid state: test'
c,_=w.compare(a,f);check('Incomplete run: deltas withheld',c['B_minus_A_mV'] is None and not c['final_spatial_comparison_same_time'])
check('Saved config reusable in dimensionless module',len(dimensionless.groups(a['scenario']['config']))==3)
print('ALL PASS')
