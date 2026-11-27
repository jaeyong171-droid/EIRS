"""Reproducible offline synthetic tests. Optional real files not bundled."""
import copy,io,zipfile
from pathlib import Path
import numpy as np
import experimental as e
import workspace as w
import pulse,core
from tlm_batch_fit import tlm

n=0
def check(name,x):
    global n
    assert x,name
    n+=1;print(name,'PASS')
def reject(name,fn):
    try:fn()
    except ValueError:check(name,True);return
    raise AssertionError(name)

def imp(raw,name,kind,sep='auto'):
    rows,info=e.read_rows(raw,name,sep);h=e.suggest_header(rows,kind);m=e.suggest_mapping(e.columns(rows,h),kind);d=e.normalize(rows,kind,m,h);return d,e.metadata(raw,name,kind,m,h,h+1,len(rows),False,info,d)

raw=b'EC-Lab ASCII FILE\nNb header lines : 4\nExample synthetic\nfreq/Hz\tRe(Z)/Ohm\t-Im(Z)/Ohm\n100\t5\t2\n10\t6\t3\n1\t7\t4\n'
d,meta=imp(raw,'sim.mpt','EIS');check('MPT header and signed -Im conversion',meta['header_row_1based']==4 and np.allclose(d.Zimag_ohm,[-2,-3,-4]))
raw=b'freq/kHz;Re(Z)/kOhm;Im(Z)/kOhm\n1;0,01;-0,001\n0,1;0,02;-0,002\n0,01;0,03;-0,003\n';rows,info=e.read_rows(raw,'sim.csv',';');m=e.suggest_mapping(e.columns(rows,0),'EIS');d=e.normalize(rows,'EIS',m,0,decimal_comma=True);check('Explicit decimal comma and kHz/kOhm',np.allclose(d.f_Hz,[1000,100,10]) and np.allclose(d.Zreal_ohm,[10,20,30]))
rows,info=e.read_rows(b'100,5,-2\n10,6,-3\n1,7,-4\n','raw.csv');check('No guessing of headerless units',e.suggest_header(rows,'EIS') is None and e.suggest_mapping(e.columns(rows,None),'EIS')=={})
m={'f_Hz':(0,'Hz'),'Zreal_ohm':(1,'ohm'),'Zimag_ohm':(2,'ohm')};check('Manual headerless mapping',len(e.normalize(rows,'EIS',m))==3)
reject('Duplicate frequency rejected',lambda:e.normalize([['100','5','-2'],['100','6','-3'],['1','7','-4']],'EIS',m))
reject('Malformed data not silently dropped',lambda:e.normalize(rows+[['bad','1','2']],'EIS',m))
reject('Repeated columns rejected',lambda:e.normalize(rows,'EIS',m|{'Zimag_ohm':(1,'ohm')}))
raw=(Path(__file__).parent/'examples/synthetic_ca.csv').read_bytes();d,meta=imp(raw,'synthetic_ca.csv','Time series');a,_,hasv=pulse.read({'text':d.to_csv(index=False)});check('CA mA to A and legacy module compatibility',abs(d.current_A.iloc[0]-.00012)<1e-12 and hasv and np.allclose(a[:,1],d.current_A))
reject('Time reset rejected',lambda:imp(b'time/s\tI/mA\n0\t1\n1\t1\n0\t1\n','reset.txt','Time series'))
check('Conductivity dimensional conversion',abs(e.conductivity(10,.09)-9)<1e-12)
g=e.electrode_geometry(16,60,96,4.5,190);check('Coating-only geometry',abs(g['coating_density_gcm3']-8/3)<1e-12 and abs(g['window_capacity_mAhcm2']-2.9184)<1e-12 and abs(g['porosity']-(1-(8/3)/4.5))<1e-12)
reject('Impossible porosity rejected',lambda:e.electrode_geometry(30,10,96,4.5,190))
a=e.exchange_current(20,1.5,70,25,2);b=e.exchange_current(10,1.5,70,25,1);check('Symmetric Rct convention',a==b and abs(a['j0_mAcm3']-244.690)<.01)
t=e.blocking_factor(200,.3,1.5,70,.3);check('Single electrode blocking factor',abs(t['tortuosity']-(.3*.3*200*1.5/(1000*.007)))<1e-12)
reject('Unphysical tortuosity factor rejected',lambda:e.blocking_factor(1,.3,1.5,70,.3))
# Exact synthetic blocking impedance, same topology as core.fit_tlm.
f=np.logspace(6,-1,65);jw=2j*np.pi*f;z=20+2*tlm(200,1/(.01*jw**.93))+30/(1+(jw*1e-7)**.8)
raw=('freq/Hz\tRe(Z)/Ohm\tIm(Z)/Ohm\n'+'\n'.join(f'{x:.16g}\t{y.real:.16g}\t{y.imag:.16g}' for x,y in zip(f,z))).encode();d,meta=imp(raw,'synthetic_blocking.txt','EIS');fit,pred=e.fit_blocking(d,.099,1.001e6);check('Blocking fit recovers single-electrode Rion',abs(fit['Rion_single_ohm']-200)<.01 and fit['relative_RMSE_pct']<.001)
# Transfer creates a new profile; source and old scenarios remain unchanged.
p=w.new_project();orig=copy.deepcopy(p['profiles'][0]);params={'resistance_ohm':15.,'cell_constant_cm_inv':.09};r=e.register(p,p['profiles'][0],'derived electrolyte',{'kappa_mScm':6},'conductivity',params,'Synthetic QA fixture',25,True,synthetic=True)
check('New profile / immutable template / inherited field distinction',r['values']['kappa_mScm']==6 and p['profiles'][0]==orig and r['experimental_evidence'][-1]['inherited_fields']==sorted(set(orig['values'])-{'kappa_mScm'}))
check('Synthetic provenance retained',r['source']==w.SOURCES[0]);check('Evidence JSON survives project restore',w.load(w.dumps(p).encode())==p)
reject('Unconfirmed registration rejected',lambda:e.register(p,orig,'bad',{'kappa_mScm':6},'conductivity',params,'QA',25,False))
reject('Inconsistent patch rejected',lambda:e.register(p,orig,'bad',{'kappa_mScm':9},'conductivity',params,'QA',25,True))
q=copy.deepcopy(p['profiles'][2]);q['values']['scale_mode']='reference';inputs=dict(rct_ohm=20.,area_cm2=1.5,thickness_um=q['values']['thickness_um'],T_C=25.,electrodes=2);patch={'j0_mAcm3':e.exchange_current(**inputs)['j0_mAcm3']}
reject('Reference-scale j0 transfer rejected',lambda:e.register(p,q,'bad',patch,'exchange',inputs,'QA',25,True))
r=e.register(p,p['profiles'][2],'derived geometry',{'thickness_um':60,'porosity':g['porosity']},'geometry',dict(loading_mgcm2=16,thickness_um=60,active_wt_pct=96,solid_density_gcm3=4.5,specific_capacity_mAhg=190),'Synthetic QA fixture',30,True,synthetic=True)
check('Window capacity not substituted for full stoichiometric capacity',r['values']['capacity_mAhcm3']==p['profiles'][2]['values']['capacity_mAhcm3'] and r['reference_T_C'] is None)
print(f'ALL {n} PASS')
