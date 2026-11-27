"""Streamlit experiment importer and explicitly confirmed parameter transfer."""
from pathlib import Path
import copy, hashlib
import numpy as np
import pandas as pd
import streamlit as st
import experimental as ex
import workspace as ws
import workspace_ui as work
import ui_helpers as ui
ROOT=Path(__file__).resolve().parent


def stage(kind,frame,meta):
    if kind=='EIS':
        st.session_state['imported_eis']={'text':frame[['f_Hz','Zreal_ohm','Zimag_ohm']].to_csv(index=False,header=False),'meta':meta}
        st.session_state['eis_source']='Use normalized import';st.session_state.pop('legacy_EIS / DRT / TLM_Use normalized import',None)
        ui.jump('EIS / DRT / TLM')
    else:
        st.session_state['imported_ca']={'text':frame.to_csv(index=False),'meta':meta}
        st.session_state['ca_source']='Use normalized import';st.session_state.pop('legacy_CA / Pulse_Use normalized import',None);ui.jump('CA / Pulse')


def importer():
    st.subheader('1. Import and confirm columns / 원본 업로드')
    kind=st.radio('Data type / 분석 종류',['EIS','Time series'],horizontal=True,key='ex_kind')
    source=st.radio('Data source',['Upload file','Synthetic example'],horizontal=True,key='ex_source')
    if source=='Synthetic example':
        name='synthetic_eis.csv' if kind=='EIS' else 'synthetic_ca.csv';raw=(ROOT/'examples'/name).read_bytes()
        st.caption('합성 예제 — 실측값이 아닙니다.')
    else:
        f=st.file_uploader('CSV / TXT / TSV / MPT / XLSX',type=['csv','txt','tsv','mpt','xlsx'],key='ex_upload')
        if f is None:return
        name=f.name;raw=f.getvalue()
    try:
        sep=st.selectbox('Delimiter / 구분자',['auto','\t',',',';','whitespace'],key='ex_delimiter',format_func=lambda s:'Tab' if s=='\t' else s)
        rows,info=ex.read_rows(raw,name,sep)
        if not rows:raise ValueError('Empty table')
        key=hashlib.sha256(raw).hexdigest()[:14]+'_'+kind+'_'+str(sep)
        h=ex.suggest_header(rows,kind)
        if h is None and source=='Synthetic example':h=0
        if h is None:st.info('No complete unit-labeled header recognized. Set header/data rows and confirm every column and unit manually.')
        header_num=st.number_input('Header row (1-based; 0 = no header)',min_value=0,max_value=len(rows),value=(h+1 if h is not None else 0),step=1,key='ex_hdr_'+key)
        header=int(header_num)-1 if header_num else None
        cols=ex.columns(rows,header)
        if len(cols)<2:raise ValueError('Need at least two columns; check delimiter or header row')
        start=st.number_input('First data row (1-based)',min_value=1,max_value=len(rows),value=min(len(rows),int(header_num)+1),step=1,key='ex_start_'+key+'_'+str(header_num))
        end=st.number_input('Last data row (inclusive)',min_value=int(start),max_value=len(rows),value=len(rows),step=1,key='ex_end_'+key+'_'+str(start))
        with st.expander('Raw preview / 원본 행 보기',expanded=True):
            st.dataframe(pd.DataFrame([dict(row=i+1,raw=' | '.join(str(x) for x in row)) for i,row in enumerate(rows[:min(15,len(rows))])]),hide_index=True)
        suggested=ex.suggest_mapping(cols,kind)
        if source=='Synthetic example' and kind=='EIS':suggested=dict(f_Hz=(0,'Hz'),Zreal_ohm=(1,'ohm'),Zimag_ohm=(2,'ohm'))
        fields=list(ex.REQUIRED[kind])+(['voltage_V'] if kind=='Time series' else [])
        mapping={};complete=True
        for field in fields:
            a,b=st.columns([2,1]);opts=[None]+list(range(len(cols)));suggest=suggested.get(field,(None,None))
            sel=a.selectbox(field+' column',opts,index=opts.index(suggest[0]),format_func=lambda j:'Not selected' if j is None else f'{j+1}: {cols[j]}',key='ex_map_'+key+'_'+str(header_num)+'_'+field)
            if sel is None:
                if field in ex.REQUIRED[kind]:complete=False
                continue
            units=list(ex.UNITS[field]);u=suggest[1] if sel==suggest[0] else None
            u=b.selectbox(field+' unit',['Select unit']+units,index=units.index(u)+1 if u in units else 0,key='ex_unit_'+key+'_'+str(header_num)+'_'+field+'_'+str(sel))
            if u=='Select unit':complete=False
            else:mapping[field]=(sel,u)
        dc=st.checkbox('Decimal comma (e.g. 0,25), not thousands separators',key='ex_decimal_'+key)
        confirm=st.checkbox('I checked selected rows, units, impedance sign and single sweep/segment.',key='ex_confirm_'+key)
        if st.button('Normalize data / 데이터 변환',type='primary',disabled=not(complete and confirm),key='ex_normalize'):
            d=ex.normalize(rows,kind,mapping,header,int(start)-1,int(end),dc)
            m=ex.metadata(raw,name,kind,mapping,header,int(start)-1,int(end),dc,info,d,source=='Synthetic example')
            st.session_state['exp_import']={'frame':d,'meta':m};st.session_state.pop('exp_blockfit',None)
    except Exception as e:st.error(str(e))


def snapshot():
    s=st.session_state.get('exp_import')
    if not s:return
    d,m=s['frame'],s['meta'];kind=m['kind']
    st.subheader('2. Confirm normalized data / 변환 결과')
    st.info(f"Last normalized snapshot: {m['filename']} · {m['n']} rows · SHA-256 {m['sha256'][:12]} · "+('synthetic' if m['synthetic'] else 'user upload')+'. Changing the upload or mapping does not change this snapshot until Normalize is clicked.')
    st.dataframe(d.head(20),hide_index=True)
    if kind=='EIS':
        p=d.assign(minus_Zimag=-d.Zimag_ohm);st.scatter_chart(p,x='Zreal_ohm',y='minus_Zimag')
    else:
        st.line_chart(d,x='time_s',y='current_A')
        if 'voltage_V' in d:st.line_chart(d,x='time_s',y='voltage_V')
    a,b=st.columns(2)
    a.download_button('Normalized CSV',d.to_csv(index=False),'normalized.csv','text/csv',key='ex_norm_csv')
    b.download_button('Import metadata',ws.dumps(m),'import_metadata.json','application/json',key='ex_norm_meta')
    st.button('Open EIS analysis' if kind=='EIS' else 'Open CA / Pulse analysis',on_click=stage,args=(kind,d,m),type='primary',key='ex_send')
    if st.button('Clear normalized snapshot',key='ex_clear'):
        for k in ('exp_import','exp_blockfit','imported_eis','imported_ca','eis_source','ca_source'):st.session_state.pop(k,None)
        st.rerun()
    if kind=='EIS':
        with st.expander('Optional: fit blocking symmetric-cell TLM / 차단셀 기공저항'):
            st.warning('Only for identical blocking electrodes without Faradaic reaction, with matched wetting and geometry. Rion returned is for ONE electrode. No automatic arc assignment.')
            with st.form('ex_block_form'):
                a,b=st.columns(2);lo=a.number_input('Min frequency (Hz)',value=float(d.f_Hz.min()),format='%.7g');hi=b.number_input('Max frequency (Hz)',value=float(d.f_Hz.max()),format='%.7g');arc=st.checkbox('Include optional cell-level HF arc',value=True);ok=st.checkbox('I confirm this is a blocking symmetric-cell spectrum.');go=st.form_submit_button('Fit blocking TLM')
            if go:
                st.session_state.pop('exp_blockfit',None)
                try:
                    if not ok:raise ValueError('Confirm blocking cell configuration first')
                    with st.spinner('Fitting blocking spectrum…'):r,p=ex.fit_blocking(d,lo,hi,arc)
                    st.session_state['exp_blockfit']={'fit':r,'pred':p,'meta':copy.deepcopy(m),'frequency_Hz':[lo,hi],'HF_arc':arc}
                except Exception as e:st.error(str(e))
            f=st.session_state.get('exp_blockfit')
            if f:
                r=f['fit'];st.metric('Rion · single electrode (Ω)',f"{r['Rion_single_ohm']:.6g}");st.write(r)
                p=f['pred'];plot=pd.concat([pd.DataFrame({'Zreal (Ω)':p.Zreal_ohm,'−Zimag (Ω)':-p.Zimag_ohm,'Series':'Measured'}),pd.DataFrame({'Zreal (Ω)':p.fit_real_ohm,'−Zimag (Ω)':-p.fit_imag_ohm,'Series':'Fit'})],ignore_index=True);st.scatter_chart(plot,x='Zreal (Ω)',y='−Zimag (Ω)',color='Series');st.download_button('Fit CSV',p.to_csv(index=False),'blocking_fit.csv','text/csv',key='ex_block_csv')
                st.caption('Fit residual and flags are diagnostics, not an uncertainty interval or proof of physical identifiability. Use the fitted value in the material transfer tab only after independent checks.')


def transfer():
    p=work.project();st.subheader('Experiment → material profile / 실험 물성 등록')
    st.caption('Register a derived copy, not overwrite the source profile. Other fields keep their inherited provenance. No automatic temperature adjustment.')
    methods={'conductivity':'Bulk conductivity · conductivity cell','blocking':'Tortuosity factor · blocking EIS','exchange':'Volumetric exchange current · validated Rct','geometry':'Electrode geometry · loading and thickness'}
    method=st.selectbox('Property to derive / 추출 물성',list(methods),format_func=methods.get,key='ex_method')
    items=[r for r in p['profiles'] if (r['kind']=='electrolyte' if method=='conductivity' else r['kind'] in ('positive','negative'))]
    if not items:st.info('First register a starting profile in Research workspace → Material library.');return
    template=work.choose(st,'Copy existing profile',items,'ex_template_'+method);v=template['values'];token='ex_'+method+'_'+template['id']
    T=st.number_input('Measurement / reference temperature (°C)',value=float(template['reference_T_C'] if template['reference_T_C'] is not None else 25.),key=token+'_T');evidence=None
    try:
        if method=='conductivity':
            st.caption('κ = Kcell / R. Use calibrated cell constant and isolated bulk solution resistance, not arbitrary full-cell Rs.')
            r=st.number_input('Bulk resistance (Ω)',min_value=.000001,value=10.,format='%.6g',key=token+'_R');k=st.number_input('Calibrated cell constant (cm⁻¹)',min_value=.000001,value=.09,format='%.6g',key=token+'_K');inputs={'resistance_ohm':r,'cell_constant_cm_inv':k};patch={'kappa_mScm':ex.conductivity(r,k)};result=patch
        elif method=='blocking':
            f=st.session_state.get('exp_blockfit');use=st.checkbox('Use last blocking fit',disabled=f is None,key=token+'_use') if f else False
            if use:
                r=f['fit']['Rion_single_ohm'];evidence=copy.deepcopy(f['meta']);evidence['blocking_fit']={k:f[k] for k in ('fit','frequency_Hz','HF_arc')};st.write(f['fit']);st.caption('Rion is already single-electrode: do not divide by 2 again.')
            else:r=st.number_input('Rion of ONE blocking electrode (Ω)',min_value=.000001,value=200.,format='%.6g',key=token+'_R')
            k=st.number_input('Measured blocking electrolyte conductivity (mS/cm)',min_value=.000001,value=.3,format='%.6g',key=token+'_k');a=st.number_input('Geometric area (cm²)',min_value=.000001,value=1.54,format='%.6g',key=token+'_A');L=v['thickness_um'];eps=v['porosity'];st.caption(f'Using selected electrode coating thickness {L:g} µm and porosity {eps:.4f}. Must match the blocking specimen.');inputs=dict(rion_single_ohm=r,k_block_mScm=k,area_cm2=a,thickness_um=L,porosity=eps);result=ex.blocking_factor(**inputs);patch={'tortuosity':result['tortuosity']}
            if use and f['fit']['flags']!='none':st.warning('Fit flags present; automatic transfer is blocked. Independently validate and enter a defensible single-electrode value manually.')
        elif method=='exchange':
            st.warning('Use only independently assigned, near-equilibrium charge-transfer differential resistance after pore/film contributions are separated. An EEC/DRT arc is not automatically Rct. Same electrode/electrolyte, θ and temperature required. In matched mode this sets the initial effective volumetric j0; not λ or intrinsic k0.')
            n=st.radio('Rct convention',[1,2],format_func=lambda x:'Single electrode (isolated reference)' if x==1 else 'Identical symmetric cell total Rct (divide by 2)',key=token+'_n');r=st.number_input('Assigned Rct (Ω)',min_value=.000001,value=10.,format='%.6g',key=token+'_R');a=st.number_input('Geometric area (cm²)',min_value=.000001,value=1.54,format='%.6g',key=token+'_A');L=v['thickness_um'];st.caption(f'Profile coating thickness: {L:g} µm; initial θ = {v["theta"]:g} (not SOC).');inputs=dict(rct_ohm=r,area_cm2=a,thickness_um=L,T_C=T,electrodes=n);result=ex.exchange_current(**inputs);patch={'j0_mAcm3':result['j0_mAcm3']}
        else:
            st.caption('Coating only; exclude current collector. Solid density is the true density of the dry solid mixture, not tap density. Window capacity is not model capacity over θ=0→1.')
            a,b=st.columns(2);m=a.number_input('Total coating loading (mg/cm²)',min_value=.00001,value=16.,key=token+'_m');L=b.number_input('Coating thickness (µm)',min_value=.00001,value=float(v['thickness_um']),key=token+'_L');w=a.number_input('Active mass fraction (wt%)',min_value=.01,max_value=100.,value=96.,key=token+'_w');rho=b.number_input('True dry-solid mixture density (g/cm³)',min_value=.01,value=4.5,key=token+'_rho');q=a.number_input('Measured window specific capacity (mAh/g active)',min_value=.01,value=190.,key=token+'_q');inputs=dict(loading_mgcm2=m,thickness_um=L,active_wt_pct=w,solid_density_gcm3=rho,specific_capacity_mAhg=q);result=ex.electrode_geometry(**inputs);patch={k:result[k] for k in ('thickness_um','porosity')}
        st.dataframe(pd.DataFrame([{'Property':k,'Calculated value':float(x),'Transferred':k in patch} for k,x in result.items()]),hide_index=True)
        # If the patch is incompatible, show the precise engine constraint before save.
        ws.clean_profile(template['kind'],v|patch)
        with st.form(token+'_save'):
            name=st.text_input('New profile name',value=template['name']+' · '+method);note=st.text_area('Source / sample ID / method / pairing / uncertainty',max_chars=1000,placeholder='e.g. electrolyte batch, electrode lot, SOC/θ, measurement method, replicate SD');synthetic=st.checkbox('This calculation uses illustrative/synthetic input values',value=True);ok=st.checkbox('I verified units, measurement geometry, sample pairing and physical assignment. I understand all unmodified properties remain inherited.');go=st.form_submit_button('Register derived profile / 물성 등록',type='primary')
        if go:
            if method=='blocking' and evidence and evidence['blocking_fit']['fit']['flags']!='none':raise ValueError('Flagged fit cannot be transferred directly')
            r=ex.register(p,template,name,patch,method,inputs,note,T,ok,evidence,synthetic);st.success('Registered '+r['name']+' · '+r['id'][:8]);st.caption('Select it in Research workspace → Build & simulate. Save project JSON to preserve provenance.')
    except Exception as e:st.error(str(e))


def render():
    st.title('Experiment to material / 실험 데이터 → 물성')
    st.info('Text-export importer and explicit parameter conversions. Binary MPR/IDF, automatic arc assignment, automatic SOC→θ and electrochemical mechanism inference are not supported.')
    a,b=st.tabs(['① Import & analyze / 데이터 분석','② Derive & register / 물성 등록'])
    with a:importer();snapshot()
    with b:transfer()
