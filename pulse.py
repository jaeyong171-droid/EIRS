"""CA transient screening, not a Faradaic-current separation algorithm."""
import base64, csv, io, math, re, zipfile, posixpath
from xml.etree import ElementTree as ET
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import linregress
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def xlsx_rows(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(x.file_size for x in z.infolist())>80_000_000: raise ValueError('XLSX exceeds uncompressed size limit')
        wb=ET.fromstring(z.read('xl/workbook.xml')); sheet=wb.find('m:sheets/m:sheet',NS)
        if sheet is None: raise ValueError('No sheet in workbook')
        rid=sheet.get('{'+NS['r']+'}id'); rel=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        target=next(x.get('Target') for x in rel if x.get('Id')==rid)
        path=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl',target))
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            shared=[''.join(t.text or '' for t in si.findall('.//m:t',NS)) for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',NS)]
        rows=[]
        for r in ET.fromstring(z.read(path)).findall('.//m:sheetData/m:row',NS):
            cells={}
            for c in r.findall('m:c',NS):
                col=0
                for ch in re.match(r'[A-Z]+',c.get('r','A')).group():col=col*26+ord(ch)-64
                if col>100: continue
                v=c.find('m:v',NS); val=v.text if v is not None else ''
                if c.get('t')=='s':val=shared[int(val)]
                if c.get('t')=='inlineStr':val=''.join(t.text or '' for t in c.findall('.//m:t',NS))
                cells[col-1]=val
            if cells:rows.append([cells.get(k,'') for k in range(max(cells)+1)])
    return rows,sheet.get('name')

def read(req):
    if req.get('xlsx'):
        rows,sheet=xlsx_rows(base64.b64decode(req['xlsx'],validate=True))
    else:
        text=req.get('text','').lstrip('\ufeff'); lines=[l for l in text.splitlines() if l.strip()]; sheet=None
        if not lines:raise ValueError('Empty data')
        delim='\t' if '\t' in lines[0] else ';' if ';' in lines[0] else ','
        rows=list(csv.reader(lines,delimiter=delim))
    # Require labeled columns; never infer current units from magnitude.
    def norm(s):return re.sub(r'[\s_/()\[\]→]+','',str(s)).lower().replace('μ','u').replace('µ','u')
    time={'times':1,'ts':1,'timems':.001,'tms':.001,'timemin':60,'timeh':3600}
    current={'ia':1,'currenta':1,'ima':.001,'currentma':.001,'iua':1e-6,'currentua':1e-6,'ina':1e-9,'currentna':1e-9}
    voltage={'ev':1,'voltagev':1,'potentialv':1,'emv':.001,'voltagemv':.001,'potentialmv':.001,'ewev':1,'ewevsrefv':1}
    for j,row in enumerate(rows[:50]):
        h=[norm(x) for x in row]; ti=next((k for k,x in enumerate(h) if x in time),None); ii=next((k for k,x in enumerate(h) if x in current),None); vi=next((k for k,x in enumerate(h) if x in voltage),None)
        if ti is not None and ii is not None:break
    else:raise ValueError('Header must identify units, e.g. Time /s, I /mA, optional E /V. First XLSX sheet only.')
    a=[]
    for r in rows[j+1:]:
        if not any(str(x).strip() for x in r):continue
        try:a.append([float(r[ti])*time[h[ti]],float(r[ii])*current[h[ii]],float(r[vi])*voltage[h[vi]] if vi is not None else np.nan])
        except (ValueError,IndexError):raise ValueError('Non-numeric or missing data row; clean the raw file before analysis')
    a=np.array(a,float)
    if a.ndim!=2 or len(a)<3 or not np.isfinite(a[:,:2]).all() or (vi is not None and not np.isfinite(a[:,2]).all()):raise ValueError('Need at least three finite samples')
    if np.any(np.diff(a[:,0])<=0):raise ValueError('Time must increase strictly; split repeated pulse segments before import')
    return a,sheet,vi is not None

def csvout(header,rows):
    f=io.StringIO(); w=csv.writer(f);w.writerow(header);w.writerows(rows);return f.getvalue()
def plot(t,i,q,lo,hi):
    fig,ax=plt.subplots(2,1,figsize=(8,5.6),sharex=True,constrained_layout=True)
    ax[0].plot(t,i*1e6,lw=.8,color='#24659a');ax[0].axvspan(lo,hi,color='#137e75',alpha=.15);ax[0].set_ylabel('Measured I (µA)'); ax[0].set_title('CA transient • selected averaging window')
    ax[1].plot(t,q/3.6,lw=1.4,color='#137e75');ax[1].set_ylabel('Net charge (mAh)');ax[1].set_xlabel('Recorded time (s)')
    for x in ax:x.grid(alpha=.18)
    b=io.BytesIO();fig.savefig(b,format='png',dpi=150);plt.close(fig);return base64.b64encode(b.getvalue()).decode()
def analyze(req):
    a,sheet,has_v=read(req);t,i,v=a.T;dt=np.diff(t);q=cumulative_trapezoid(i,t,initial=0);qa=cumulative_trapezoid(abs(i),t,initial=0)
    def opt(k):
        val=req.get(k);return None if val in ('',None) else float(val)
    lo=opt('lo');hi=opt('hi');lo=t[-1]-.1*(t[-1]-t[0]) if lo is None else lo;hi=t[-1] if hi is None else hi
    if not t[0]<=lo<hi<=t[-1]:raise ValueError('Window must lie within recorded time')
    # Exact endpoints by interpolation, time-weighted mean for nonuniform sampling.
    m=(t>lo)&(t<hi);tw=np.r_[lo,t[m],hi];iw=np.interp(tw,t,i);vw=np.interp(tw,t,v) if has_v else None
    mean=float(cumulative_trapezoid(iw,tw,initial=0)[-1]/(hi-lo))
    slope=float(linregress(tw,iw).slope); drift=abs(slope)*(hi-lo)/max(abs(mean),1e-30)*100
    rs=opt('rs');ocp=opt('ocp');e=opt('e');cap=opt('capacity');temp=opt('temperature');theta=opt('theta');eta=None
    for k in (rs,ocp,e,cap,temp,theta):
        if k is not None and not math.isfinite(k):raise ValueError('Metadata must be finite')
    if rs is not None and rs<0:raise ValueError('Rs must be nonnegative')
    if cap is not None and cap<=0:raise ValueError('Capacity must be positive')
    if theta is not None and not 0<=theta<=1:raise ValueError('theta must be between 0 and 1')
    if temp is not None and temp<=-273.15:raise ValueError('Temperature must exceed absolute zero')
    # signed anodic current positive; measured WE potential vs independent reference
    potential=v if has_v else np.full_like(t,e) if e is not None else None
    if potential is not None and ocp is not None and rs is not None:
        eta=(potential-ocp-i*rs)*1000
    emean=None if eta is None else float(np.interp(lo,t,eta)+np.interp(hi,t,eta))/2 if len(tw)==2 else float(cumulative_trapezoid(np.interp(tw,t,eta),tw,initial=0)[-1]/(hi-lo))
    warnings=['Measured current includes all processes; no automatic Faradaic separation. Charge excludes time before first sample.','Single trace cannot identify BV/MHC/CIET parameters.']
    if not has_v:warnings.append('No measured potential column. Any applied potential is user-supplied metadata.')
    if np.median(dt)>=.1:warnings.append('Sampling >= 0.1 s; fast capacitive response and early kinetics may be unresolved.')
    if drift>2:warnings.append('Selected window linear drift exceeds 2% (screening threshold, not a proof of steady state).')
    summary={'sheet':sheet or 'text','n':len(t),'start_s':float(t[0]),'end_s':float(t[-1]),'median_dt_s':float(np.median(dt)),'first_I_mA':float(i[0]*1000),'last_I_mA':float(i[-1]*1000),'min_I_mA':float(i.min()*1000),'max_I_mA':float(i.max()*1000),'net_charge_mAh':float(q[-1]/3.6),'absolute_charge_mAh':float(qa[-1]/3.6),'window_start_s':lo,'window_end_s':hi,'window_mean_I_mA':mean*1000,'window_slope_uA_per_h':slope*1e6*3600,'window_linear_drift_pct':drift,'eta_window_mV':emean,'net_charge_fraction_pct':None if cap is None else float(q[-1]/3.6/cap*100)}
    downloads={'ca_processed.csv':csvout(['time_s','I_A','E_V','eta_est_mV','net_charge_C','abs_charge_C'],zip(t,i,potential if potential is not None else ['']*len(t),eta if eta is not None else ['']*len(t),q,qa)), 'ca_summary.csv':csvout(summary.keys(),[summary.values()])}
    if req.get('confirmed') and emean is not None and temp is not None:
        downloads['kinetic_candidate.csv']=csvout(['T_C','eta_mV','I_A','theta','composition','window_start_s','window_end_s','qualification'],[[temp,emean,mean,'' if theta is None else theta,str(req.get('composition','')),lo,hi,'user-confirmed candidate; measured-current average, not independently separated']])
    return {'summary':summary,'warnings':warnings,'downloads':downloads,'plot':plot(t,i,q,lo,hi)}
