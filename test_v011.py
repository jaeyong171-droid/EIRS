import fullcell, calibration
import numpy as np
for j in (-1,0,1,3):
    s,d,p,rad,w=fullcell.solve(dict(current_mAcm2=j,duration_s=120))
    assert s['stop_reason']=='duration reached' and s['max_solid_balance_molcm2']<1e-12 and s['max_salt_balance_molcm2']<1e-12 and s['max_current_balance_Acm2']<1e-10
    assert np.max(abs(p.ionic_mAcm2+p.electronic_mAcm2+j))<1e-8
    if j:assert np.sign(d.theta_negative.iloc[-1]-d.theta_negative.iloc[0])==np.sign(j) and np.sign(d.theta_positive.iloc[-1]-d.theta_positive.iloc[0])==-np.sign(j)
    else:assert abs(s['final_voltage_V']-3.7)<1e-10
    print('Conservation / current direction:',j,'PASS',s['final_voltage_V'])
for j,lo,hi,reason in [(1,2.7,3.8,'upper voltage cutoff'),(-1,3.6,4.25,'lower voltage cutoff')]:
    s,*_=fullcell.solve(dict(current_mAcm2=j,duration_s=600,V_min=lo,V_max=hi));assert s['stop_reason']==reason,(j,s);assert abs(s['final_voltage_V']-(hi if j>0 else lo))<1e-4;print(reason,'PASS',s['elapsed_s'])
vs=[]
for n,dt in [(6,20),(12,10),(24,5)]:
    s,*_=fullcell.solve(dict(nx=n,nr=n,ns=n//2,dt_s=dt,duration_s=600));vs.append(s['final_voltage_V'])
assert abs(vs[-1]-vs[-2])<.001;print('mesh/time',vs,'delta mV',1000*abs(vs[-1]-vs[-2]))
s,*_=fullcell.solve(dict(current_mAcm2=0,duration_s=10,negative=dict(ocp_csv='theta,U_V\n0,0.3\n1,0.05'),positive=dict(ocp_csv='theta,U_V\n0,4.6\n1,3.3')));assert abs(s['final_voltage_V']-(4.6-1.3*.65-(.3-.25*.4)))<1e-10;print('OCP table PASS')
b,c=calibration.demo();r=calibration.calibrate(b,c,['positive.j0_mAcm3']);assert abs(r['parameters'].multiplier.iloc[0]-1.5)<.01;assert r['metrics'].RMSE_mV.max()<.5;print(r['parameters'].to_string(index=False));print(r['metrics'].to_string(index=False))
try:calibration.calibrate(b,[c[0],dict(c[0],name='copy',role='holdout')],['positive.j0_mAcm3']);raise AssertionError('duplicate accepted')
except ValueError as e:print('Duplicate holdout rejected:',e)
print('PASS')
