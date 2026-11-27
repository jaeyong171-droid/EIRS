"""Traceable experiment-to-parameter bridge. No automatic physical arc assignment.
All conversions use geometric area and coating thickness, not active surface area.
"""
import copy,csv,hashlib,io,math,re
from pathlib import Path
import numpy as np
import pandas as pd
import workspace as ws

LIMIT=5_000_000
F=96485.33212
R=8.314462618

def norm(s):return re.sub(r'[^a-z0-9+\-]','',str(s).lower().replace('µ','u').replace('μ','u').replace('Ω','ohm').replace('ω','ohm').replace('−','-'))
# label -> (canonical field, multiplier). Labels with absent units are deliberately not recognized.
ALIASES={}
for k,units in {
 'f_Hz':{'Hz':['freq/Hz','frequency/Hz','f_Hz','frequency (Hz)'],'kHz':['freq/kHz','frequency/kHz']},
 'Zreal_ohm':{'ohm':['Re(Z)/Ohm','Re(Z)/Ω','Zreal_ohm','Zreal (ohm)','Zreal/Ohm'],'kohm':['Re(Z)/kOhm']},
 'Zimag_ohm':{'ohm':['Im(Z)/Ohm','Im(Z)/Ω','Zimag_ohm','Zimag/Ohm'],'kohm':['Im(Z)/kOhm'],'negative ohm':['-Im(Z)/Ohm','-Im(Z)/Ω','-Zimag/Ohm']},
 'time_s':{'s':['time/s','time_s','t/s','time (s)'],'ms':['time/ms'],'min':['time/min'],'h':['time/h']},
 'current_A':{'A':['I/A','current/A','current_A'],'mA':['I/mA','current/mA','<I>/mA'],'uA':['I/uA','current/uA'],'nA':['I/nA','current/nA']},
 'voltage_V':{'V':['E/V','Ewe/V','Ewe vs. Ref/V','voltage/V','voltage_V','potential/V'],'mV':['E/mV','voltage/mV','potential/mV']},
 }.items():
    for u,names in units.items():
        for n in names:ALIASES[norm(n)]=(k,u)
# Legacy examples explicitly define f_Hz,Zreal,Zimag as Hz/ohm in README; generic bare names require unit confirmation.
UNITS={'f_Hz':{'Hz':1.,'kHz':1000.},'Zreal_ohm':{'ohm':1.,'kohm':1000.},'Zimag_ohm':{'ohm':1.,'negative ohm':-1.,'kohm':1000.,'negative kohm':-1000.},'time_s':{'s':1.,'ms':.001,'min':60.,'h':3600.},'current_A':{'A':1.,'mA':.001,'uA':1e-6,'nA':1e-9},'voltage_V':{'V':1.,'mV':.001}}
REQUIRED={'EIS':('f_Hz','Zreal_ohm','Zimag_ohm'),'Time series':('time_s','current_A')}

def read_rows(raw,name,delimiter='auto'):
    if not raw or len(raw)>LIMIT:raise ValueError('File must contain 1 byte–5 MB.')
    if name.lower().endswith('.xlsx'):
        import pulse
        rows,sheet=pulse.xlsx_rows(raw)
        if len(rows)>150000:raise ValueError('Limit: 150,000 rows')
        return rows,{'format':'XLSX first sheet','sheet':sheet}
    if not name.lower().endswith(('.txt','.csv','.tsv','.mpt')):raise ValueError('Use text export CSV/TXT/TSV/MPT or XLSX, not binary MPR/IDF.')
    encodings=('utf-16','utf-8-sig','cp949','cp1252') if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else ('utf-8-sig','cp949','cp1252')
    for enc in encodings:
        try:text=raw.decode(enc);break
        except UnicodeError:continue
    else:raise ValueError('Unsupported text encoding')
    if '\x00' in text:raise ValueError('Binary or unsupported text encoding')
    lines=text.splitlines()
    if delimiter=='auto':
        scores={d:sum(min(20,len(l.split(d))-1) for l in lines[:500] if l.strip()) for d in ('\t',';',',')}
        delimiter=max(scores,key=scores.get) if max(scores.values()) else 'whitespace'
    if delimiter not in ('\t',';',',','whitespace'):raise ValueError('Unsupported delimiter')
    rows=[l.split() for l in lines] if delimiter=='whitespace' else list(csv.reader(io.StringIO(text),delimiter=delimiter))
    if len(rows)>150000:raise ValueError('Limit: 150,000 rows')
    return rows,{'format':'text','encoding':enc,'delimiter':delimiter}

def suggest_header(rows,kind):
    required=set(REQUIRED[kind])
    for i,row in enumerate(rows[:500]):
        found={ALIASES[norm(x)][0] for x in row if norm(x) in ALIASES}
        if required<=found:return i
    return None

def columns(rows,header):
    if header is None:return [f'Column {j+1}' for j in range(max((len(r) for r in rows[:500]),default=0))]
    if not 0<=header<len(rows):raise ValueError('Header row outside table')
    return [str(x).strip() or f'Column {j+1}' for j,x in enumerate(rows[header])]

def suggest_mapping(cols,kind):
    out={}
    for j,c in enumerate(cols):
        a=ALIASES.get(norm(c))
        if a and a[0] in (*REQUIRED[kind],*(['voltage_V'] if kind=='Time series' else [])) and a[0] not in out:out[a[0]]=(j,a[1])
    return out

def normalize(rows,kind,mapping,header=None,start=None,end=None,decimal_comma=False):
    required=set(REQUIRED[kind]);allowed=required|({'voltage_V'} if kind=='Time series' else set())
    if not required<=mapping.keys() or not mapping.keys()<=allowed:raise ValueError('Map every required column')
    if len({v[0] for v in mapping.values()})!=len(mapping):raise ValueError('Columns must be distinct')
    for field,(j,u) in mapping.items():
        if not isinstance(j,int) or j<0 or u not in UNITS[field]:raise ValueError('Invalid mapping or unit')
    start=(header+1 if header is not None else 0) if start is None else int(start);end=len(rows) if end is None else int(end)
    if not 0<=start<end<=len(rows):raise ValueError('Invalid selected row range')
    vals=[]
    for i in range(start,end):
        row=rows[i]
        if not any(str(x).strip() for x in row):continue
        try:
            v=[float(str(row[j]).strip().replace(',','.') if decimal_comma else str(row[j]).strip())*UNITS[k][u] for k,(j,u) in mapping.items()]
        except (ValueError,IndexError):raise ValueError(f'Non-numeric/missing selected column at row {i+1}; adjust the selected range, do not silently drop rows.')
        vals.append(v)
    d=pd.DataFrame(vals,columns=list(mapping));a=d.to_numpy(float)
    if len(d)<3 or not np.isfinite(a).all():raise ValueError('At least three finite rows required')
    if kind=='EIS':
        if (d.f_Hz<=0).any() or d.f_Hz.duplicated().any() or ((d.Zreal_ohm==0)&(d.Zimag_ohm==0)).any():raise ValueError('Invalid/duplicate frequencies or zero impedance; separate sweeps first')
        d=d.sort_values('f_Hz',ascending=False).reset_index(drop=True)
    elif (np.diff(d.time_s)<=0).any():raise ValueError('Time must increase strictly; select one segment')
    return d

def metadata(raw,name,kind,mapping,header,start,end,decimal_comma,info,d,synthetic=False):
    return {'filename':Path(name).name,'sha256':hashlib.sha256(raw).hexdigest(),'normalized_sha256':hashlib.sha256(d.to_csv(index=False).encode()).hexdigest(),'kind':kind,'mapping':{k:list(v) for k,v in mapping.items()},'header_row_1based':None if header is None else header+1,'data_rows_1based':[start+1,end],'decimal_comma':decimal_comma,'format':info,'n':len(d),'synthetic':bool(synthetic)}

def positive(**kw):
    if any(not math.isfinite(float(v)) or float(v)<=0 for v in kw.values()):raise ValueError('All geometry/resistance/density values must be finite and positive: '+', '.join(kw))

def conductivity(resistance_ohm,cell_constant_cm_inv):
    positive(R=resistance_ohm,K=cell_constant_cm_inv)
    return 1000*cell_constant_cm_inv/resistance_ohm

def blocking_factor(rion_single_ohm,k_block_mScm,area_cm2,thickness_um,porosity):
    positive(R=rion_single_ohm,k=k_block_mScm,A=area_cm2,L=thickness_um)
    if not 0<porosity<1:raise ValueError('Porosity must be a fraction between 0 and 1')
    k_eff=1000*thickness_um*1e-4/(rion_single_ohm*area_cm2)
    tau=k_block_mScm*porosity/k_eff
    if tau<1:raise ValueError('Computed tortuosity factor <1; check Rion convention, geometry and conductivity')
    return {'tortuosity':tau,'k_eff_mScm':k_eff}

def exchange_current(rct_ohm,area_cm2,thickness_um,T_C,electrodes):
    positive(R=rct_ohm,A=area_cm2,L=thickness_um,T=T_C+273.15)
    if electrodes not in (1,2):raise ValueError('Choose single electrode or identical symmetric pair')
    r_single=rct_ohm/electrodes
    j0=1000*R*(T_C+273.15)/F/(r_single*area_cm2*thickness_um*1e-4)
    return {'j0_mAcm3':j0,'Rct_single_ohm':r_single}

def electrode_geometry(loading_mgcm2,thickness_um,active_wt_pct,solid_density_gcm3,specific_capacity_mAhg):
    positive(loading=loading_mgcm2,thickness=thickness_um,density=solid_density_gcm3,capacity=specific_capacity_mAhg)
    if not 0<active_wt_pct<=100:raise ValueError('Active fraction must be 0–100 wt%')
    rho=loading_mgcm2*.001/(thickness_um*1e-4);eps=1-rho/solid_density_gcm3
    if not 0<eps<1:raise ValueError('Calculated porosity outside (0,1); check coating-only mass/thickness and solid mixture density')
    q=loading_mgcm2*.001*active_wt_pct/100*specific_capacity_mAhg
    return {'thickness_um':thickness_um,'porosity':eps,'coating_density_gcm3':rho,'active_loading_mgcm2':loading_mgcm2*active_wt_pct/100,'window_capacity_mAhcm2':q,'window_capacity_mAhcm3':q/(thickness_um*1e-4)}

def fit_blocking(d,fmin,fmax,arc=True):
    import core
    if not 0<fmin<fmax:raise ValueError('Invalid frequency band')
    f,z=core.parse_eis(d[['f_Hz','Zreal_ohm','Zimag_ohm']].to_csv(index=False,header=False),False,fmin,fmax)
    if len(f)>500:raise ValueError('Interactive fit limit: 500 frequencies')
    fit,pred=core.fit_tlm(f,z,'simple',starts=7,blocking=True,arc=arc)
    return {k:float(v) if isinstance(v,np.number) else v for k,v in fit.items()},pd.DataFrame({'f_Hz':f,'Zreal_ohm':z.real,'Zimag_ohm':z.imag,'fit_real_ohm':pred.real,'fit_imag_ohm':pred.imag})

def register(project,template,name,patch,method,inputs,source_note,T_C,confirmed,evidence=None,synthetic=False):
    """Make a new immutable profile; never label inherited values as independently measured."""
    if not confirmed or not str(source_note).strip():raise ValueError('Confirm physical assignment and enter source/sample details')
    allowed={'conductivity':('electrolyte',{'kappa_mScm'}),'blocking':('electrode',{'tortuosity'}),'exchange':('electrode',{'j0_mAcm3'}),'geometry':('electrode',{'porosity','thickness_um'})}
    typ,keys=allowed[method];kind=template['kind']
    if set(patch)!=keys or (kind!='electrolyte' if typ=='electrolyte' else kind not in ('positive','negative')):raise ValueError('Patch does not match profile type')
    if method=='exchange' and template['values'].get('scale_mode','matched')!='matched':raise ValueError('j0 patch requires matched mode; reference-scale kinetics must be calibrated separately')
    if not math.isfinite(float(T_C)):raise ValueError('Invalid measurement temperature')
    if method in ('blocking','exchange') and abs(float(inputs['thickness_um'])-template['values']['thickness_um'])>1e-6:raise ValueError('Measurement thickness differs from selected electrode profile')
    if method=='blocking' and abs(float(inputs['porosity'])-template['values']['porosity'])>1e-8:raise ValueError('Measurement porosity differs from selected electrode profile')
    if method=='conductivity':expected={'kappa_mScm':conductivity(**inputs)}
    elif method=='blocking':expected={'tortuosity':blocking_factor(**inputs)['tortuosity']}
    elif method=='exchange':
        if float(inputs['T_C'])!=float(T_C):raise ValueError('Temperature mismatch')
        expected={'j0_mAcm3':exchange_current(**inputs)['j0_mAcm3']}
    else:
        g=electrode_geometry(**inputs);expected={k:g[k] for k in keys}
    if any(not math.isclose(float(patch[k]),float(expected[k]),rel_tol=1e-10,abs_tol=1e-12) for k in keys):raise ValueError('Patch inconsistent with derived inputs')
    if method=='blocking' and evidence and evidence.get('blocking_fit',{}).get('fit',{}).get('flags','none')!='none':raise ValueError('Flagged blocking fit: direct transfer not allowed')
    v=copy.deepcopy(template['values']);v.update(patch)
    rec={'method':method,'patch':patch,'inputs':inputs,'source_note':str(source_note),'T_C':float(T_C),'template_id':template['id'],'template_source':template['source'],'template_reference_T_C':template['reference_T_C'],'inherited_fields':sorted(set(v)-set(patch)),'raw_evidence':evidence,'synthetic':bool(synthetic or (evidence or {}).get('synthetic',False)),'created':ws.now()}
    ws.dumps(rec)
    notes=f"Mixed provenance. Updated only {', '.join(patch)} by {method} at {T_C} °C. Source: {source_note}. Other fields inherited from {template['name']} ({template['source']}); not newly measured. See experimental_evidence."
    # The project-wide reference temperature is only meaningful if all inherited properties share it.
    ref=float(T_C) if template['reference_T_C']==float(T_C) else None
    source=ws.SOURCES[0] if rec['synthetic'] else 'Derived / mixed provenance'
    new=ws.add_profile(project,kind,name,v,source,ref,notes)
    new['experimental_evidence']=copy.deepcopy(template.get('experimental_evidence',[]))+[rec]
    return new
