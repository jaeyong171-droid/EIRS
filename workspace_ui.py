"""Guided project workspace, session state + portable JSON download/upload."""
import copy,json
import pandas as pd
import streamlit as st
import ui_helpers as ui
import workspace as ws
import fullcell


def project():
    if 'research_project' not in st.session_state:st.session_state['research_project']=ws.new_project()
    return st.session_state['research_project']

def revision():return st.session_state.get('project_rev',0)
def refresh():
    st.session_state['project_rev']=revision()+1
    st.rerun()

def clear_staged():
    for k in list(st.session_state):
        if k.startswith('workspace_input_') or k in ('exp_import','exp_blockfit','imported_eis','imported_ca','eis_source','ca_source','full','full_run_config','dim_groups','sens_custom_horizon','sens_custom_cutoff','cal'):st.session_state.pop(k,None)

def message(fn):
    try:
        with st.spinner('Processing… / 처리 중'):return fn()
    except Exception as e:st.error(str(e));return None

def choose(container,label,items,key):
    return container.selectbox(label,items,format_func=lambda r:r['name']+' · '+r['id'][:6],key=key)

def send_to(page,scenario):
    st.session_state['workspace_input_'+page]={'config':copy.deepcopy(scenario['config']),'name':scenario['name'],'token':ws.uid()}
    for k in {'Full-cell simulation · v0.10':['full','full_run_config'],'Dimensionless design · v0.14':['dim_groups'],'Global sensitivity · v0.15':['sens_custom_horizon','sens_custom_cutoff'],'Calibration & holdout · v0.11':['cal']}.get(page,[]):st.session_state.pop(k,None)
    ui.jump(page)

def module_config(page,key,default):
    r=st.session_state.get('workspace_input_'+page)
    if r:
        st.info('Project snapshot: '+r['name']+' · editable copy. Changes here do not alter the saved scenario.')
        if st.button('Return to independent defaults',key='reset_'+key):
            st.session_state.pop('workspace_input_'+page,None);st.rerun()
        base=fullcell.defaults();raw=copy.deepcopy(r['config']);base.update({k:v for k,v in raw.items() if k not in ('positive','negative')})
        for side in ('positive','negative'):base[side].update(raw.get(side,{}))
        return base,key+'_'+r['token']
    return default,key

def profile_form(p,rev):
    kind=st.selectbox('Profile type / 물성 종류',['electrolyte','positive','negative'],format_func=lambda k:{'electrolyte':'Electrolyte / 전해액','positive':'Positive electrode / 양극','negative':'Negative electrode / 음극'}[k],key=f'ws_kind_{rev}')
    existing=[r for r in p['profiles'] if r['kind']==kind]
    options=[None]+existing
    template=st.selectbox('Start from / 복제할 물성',options,format_func=lambda r:'Synthetic defaults' if r is None else r['name']+' · '+r['id'][:6],key=f'ws_template_{rev}_{kind}')
    token=f'ws_profile_{rev}_{kind}_'+(template['id'] if template else 'new')
    values=copy.deepcopy(template['values'] if template else ws.defaults(kind))
    with st.form(token):
        name=st.text_input('Profile name / 이름',value=(template['name']+' copy') if template else '')
        source=st.selectbox('Provenance / 출처',ws.SOURCES,index=ws.SOURCES.index(template['source']) if template else 0)
        known=st.checkbox('Reference temperature known / 기준 온도 있음',value=template['reference_T_C'] is not None if template else True)
        T=st.number_input('Reference temperature (°C)',value=float(template['reference_T_C']) if template and template['reference_T_C'] is not None else 25.)
        notes=st.text_area('Source, sample ID, method, uncertainty / 출처·측정법·불확실성',value=template['notes'] if template else 'Synthetic starting values; replace and document before experimental use.')
        if kind=='electrolyte':ui.section(values,list(ws.ELECTROLYTE),token)
        else:
            ui.section(values,['model','thickness_um','theta','porosity','tortuosity','j0_mAcm3','radius_um','Ds_cm2s','capacity_mAhcm3','sigma_Scm'],token)
            with st.expander('OCP and advanced kinetic parameters'):
                ui.section(values,['U_ref_V','U_slope_V',*ws.KINETICS],token)
                ocp=st.file_uploader('OCP CSV: theta,U_V (optional)',type=['csv'],key=token+'_ocp')
                remove=st.checkbox('Clear stored OCP table / 기존 OCP 삭제',key=token+'_clear')
                if values.get('ocp_csv'):st.caption('Stored OCP table will be reused unless replaced or cleared.')
        go=st.form_submit_button('Register new profile / 물성 등록',type='primary')
    if go:
        def save():
            if kind!='electrolyte':
                if remove:values['ocp_csv']=''
                elif ocp is not None:values['ocp_csv']=ocp.getvalue().decode('utf-8-sig')
            return ws.add_profile(p,kind,name,values,source,T if known else None,notes)
        if message(save):refresh()

def build_form(p,rev):
    options={k:[r for r in p['profiles'] if r['kind']==k] for k in ['electrolyte','positive','negative']}
    if not all(options.values()):st.info('Register at least one electrolyte, positive and negative profile first.');return
    a,b,c=st.columns(3)
    e=choose(a,'Electrolyte',options['electrolyte'],f'ws_e_{rev}');pos=choose(b,'Positive',options['positive'],f'ws_p_{rev}');neg=choose(c,'Negative',options['negative'],f'ws_n_{rev}')
    selected=[e,pos,neg];token='ws_build_'+str(rev)+'_'+''.join(r['id'][:10] for r in selected)
    base=ws.compose(*selected)
    st.caption('Selected values are copied into a new scenario. Kinetic properties belong to a specific electrode–electrolyte pair; replace them when changing electrolyte if required. No automatic temperature or chemistry conversion is applied.')
    with st.form(token):
        name=st.text_input('Scenario name / 조건 이름',value=e['name']+' | '+pos['name'])
        cfg=ui.editor(token,base)
        confirm=st.checkbox('I checked the electrode–electrolyte pairing, initial θ, units and temperature applicability.')
        go=st.form_submit_button('Save scenario / 조건 저장',type='primary')
    if go:
        def save():
            if not confirm:raise ValueError('Confirm pairing and applicability before saving')
            q=json.loads(cfg);r=ws.add_scenario(p,name,q,selected);return r
        if message(save):refresh()

def run_table(runs):
    return pd.DataFrame([{'Run':r['scenario']['name'],'ID':r['id'][:8],'Status':r['status'],'Voltage (V)':r['summary']['final_voltage_V'],'Time (s)':r['summary']['elapsed_s'],'Window capacity (mAh/cm²)':r['summary']['capacity_mAhcm2'],'Warnings':len(r['warnings'])} for r in runs])

def run_choice(label,runs,key):
    return st.selectbox(label,runs,format_func=lambda r:r['scenario']['name']+' · '+r['id'][:8],key=key)

def results(p,rev):
    runs=p['runs']
    if not runs:st.info('Run one or two saved scenarios in Step 2 first.');return
    st.dataframe(run_table(runs),hide_index=True)
    a=run_choice('Run A',runs,f'ws_run_a_{rev}');b=st.selectbox('Run B (optional)',[None]+runs,format_func=lambda r:'None / single run' if r is None else r['scenario']['name']+' · '+r['id'][:8],key=f'ws_run_b_{rev}')
    if b and a['id']==b['id']:st.warning('Choose a different run for comparison.');b=None
    chosen=[a]+([b] if b else [])
    for r in chosen:
        st.write(r['scenario']['name']+' — '+r['status']+' / '+r['summary']['stop_reason'])
        for w in r['warnings']:st.warning(w)
    hist=pd.concat([ws.frame(r,'history').assign(run=('A' if i==0 else 'B')) for i,r in enumerate(chosen)],ignore_index=True)
    def chart(frame,x,y):st.line_chart(frame.pivot_table(index=x,columns='run',values=y,aggfunc='first'))
    st.markdown('**Voltage vs. time**');chart(hist,'time_s','voltage_V')
    st.markdown('**Minimum electrolyte concentration vs. time**')
    if 'min_salt_M' in hist:chart(hist,'time_s','min_salt_M')
    allow_spatial=b is None
    if b:
        c,d=ws.compare(a,b);st.subheader('Matched-time comparison');st.json(c)
        if not c['same_operating_conditions']:st.warning('Operating conditions differ. A/B deltas are withheld; curves are descriptive only.')
        if not c['both_runs_completed_or_cutoff_and_no_ECIT_screen_warning']:st.warning('At least one run has a numerical/model limit or ECIT validity warning. No quantitative delta is reported.')
        if not c['final_spatial_comparison_same_time']:st.warning('Final spatial states are not directly comparable. View each run separately.')
        allow_spatial=c['final_spatial_comparison_same_time']
        st.markdown('**Changed input parameters**');st.dataframe(d,hide_index=True)
        st.caption('Physical x is measured from the negative current collector; different geometry shifts the electrode boundaries. Parameter differences are not causal effects. Capacity is transferred charge over the simulated window, not necessarily total cell capacity.')
    if allow_spatial:
        st.markdown('**Final-state electrolyte concentration (physical x)**')
        pr=pd.concat([ws.frame(r,'profile').assign(run=('A' if i==0 else 'B')) for i,r in enumerate(chosen)])
        chart(pr,'x_um','salt_M')
        st.markdown('**Final-state local reaction current**');chart(pr,'x_um','reaction_mAcm3')
    else:
        with st.expander('Individual final-state profiles (not matched)'):
            for r in chosen:st.write(r['scenario']['name']);st.line_chart(ws.frame(r,'profile'),x='x_um',y='salt_M')
    with st.expander('Run snapshots / 정확한 계산 입력 및 출처'):
        for r in chosen:st.json(r['scenario'])
    st.download_button('Download research report + CSV + inputs (ZIP)',ws.bundle(p,chosen),'EIRS_research_report.zip','application/zip',key=f'ws_report_{rev}')

def render():
    p=project();rev=revision()
    st.title('Research workspace / 연구 프로젝트')
    st.caption('Register → build → compare → export · v0.15.3')
    st.info('Session-local workspace. Save a project JSON before closing or refreshing the app. No server-side persistent project storage. All initial examples are synthetic.')
    a,b,c=st.columns(3);a.metric('Material profiles',len(p['profiles']));b.metric('Saved scenarios',len(p['scenarios']));c.metric('Saved runs',len(p['runs']))
    step=st.radio('Project workflow / 진행 단계',['① Material library','② Build & simulate','③ Compare & report','④ Save / restore'],horizontal=True,key='ws_step')
    if step=='① Material library':
        if p['profiles']:
            st.dataframe(pd.DataFrame([{k:r[k] for k in ('name','kind','source','reference_T_C','notes')} for r in p['profiles']]),hide_index=True)
        derived=[r for r in p['profiles'] if r.get('experimental_evidence')]
        if derived:
            with st.expander('Derived property evidence / 변환 물성 근거'):
                evidence_profile=choose(st,'View profile evidence',derived,f'ws_evidence_{rev}')
                st.json(evidence_profile['experimental_evidence'])
                st.download_button('Download evidence JSON',ws.dumps(evidence_profile['experimental_evidence']),'parameter_evidence.json','application/json',key='ws_evidence_download')
        st.button('Import experimental data / 실험 물성 연결',on_click=ui.jump,args=('Experiment to material',),key='ws_to_experiment')
        profile_form(p,rev)
    elif step=='② Build & simulate':
        with st.expander('Build new scenario / 새 조건 만들기',expanded=not bool(p['scenarios'])):build_form(p,rev)
        if p['scenarios']:
            sc=choose(st,'Saved scenario / 저장된 조건',p['scenarios'],f'ws_sc_{rev}')
            for r in sc['profiles']:
                if r['reference_T_C'] is not None and r['reference_T_C']!=float(sc['config'].get('T_C',25)):st.warning(r['name']+': profile reference temperature differs from simulation. No automatic temperature correction.')
            with st.expander('Exact saved input snapshot'):
                st.json(sc['config']);st.json(sc['profiles'])
                if sc['profiles']:
                    bykind={r['kind']:r for r in sc['profiles']};original=ws.compose(bykind['electrolyte'],bykind['positive'],bykind['negative'])
                    st.caption('Overrides relative to original library values (including operation settings)');st.dataframe(ws.differences(original,sc['config']),hide_index=True)
            a,b=st.columns(2)
            if a.button('Run saved scenario',type='primary',key=f'ws_run_{rev}'):
                if message(lambda:ws.run(p,sc)):refresh()
            if b.button('Run the two synthetic demo scenarios',key=f'ws_demo_{rev}',disabled=not all(any(r['name']==name and r['profiles'] and all(v['source']==ws.SOURCES[0] for v in r['profiles']) for r in p['scenarios']) for name in ['A · reference','B · lower conductivity'])):
                def demo():
                    for name in ['A · reference','B · lower conductivity']:ws.run(p,next(r for r in p['scenarios'] if r['name']==name and r['profiles'] and all(v['source']==ws.SOURCES[0] for v in r['profiles'])))
                    return True
                if message(demo):refresh()
            target=st.selectbox('Open editable copy in analysis module',['Full-cell simulation · v0.10','Dimensionless design · v0.14','Global sensitivity · v0.15','Calibration & holdout · v0.11'],format_func=lambda x:ui.LABELS[x],key=f'ws_target_{rev}')
            st.button('Open scenario in module',on_click=send_to,args=(target,sc),key=f'ws_open_{rev}')
    elif step=='③ Compare & report':results(p,rev)
    else:
        newname=st.text_input('Project title',value=p['name'],key=f'ws_title_{rev}')
        if st.button('Update title',key=f'ws_rename_{rev}'):
            def rename():p['name']=ws.label(newname);return True
            if message(rename):refresh()
        data=ws.dumps(p).encode('utf-8')
        if len(data)>ws.LIMIT:st.warning('Project exceeds the 5 MB restore limit. Export report ZIPs and remove unneeded runs before saving a restorable file.')
        st.download_button('Save project JSON / 프로젝트 저장',data,'EIRS_project.json','application/json',key=f'ws_save_{rev}')
        f=st.file_uploader('Restore EIRS project JSON',type=['json'],key=f'ws_load_{rev}')
        confirm=st.checkbox('Replace current session project (save current work first)',key=f'ws_replace_{rev}')
        if st.button('Restore project',disabled=f is None or not confirm,key=f'ws_restore_{rev}'):
            loaded=message(lambda:ws.load(f.getvalue()))
            if loaded is not None:
                st.session_state['research_project']=loaded
                clear_staged();refresh()
        with st.expander('Manage records / 기록 삭제'):
            typ=st.selectbox('Category',['runs','scenarios','profiles'],key=f'ws_delete_type_{rev}')
            records=p[typ];r=st.selectbox('Record',records,format_func=lambda r:(r['scenario']['name'] if typ=='runs' else r['name'])+' · '+r['id'][:8],key=f'ws_delete_{rev}_{typ}') if records else None
            yes=st.checkbox('Confirm deletion',key=f'ws_delete_confirm_{rev}')
            if st.button('Delete selected record',disabled=not yes or r is None,key=f'ws_delete_button_{rev}'):
                p[typ]=[v for v in records if v['id']!=r['id']];refresh()
            st.caption('Existing scenario and run snapshots remain unchanged when a library entry is deleted.')
        clear=st.checkbox('I have saved the current project or want to discard it',key=f'ws_clear_{rev}')
        if st.button('New empty project',disabled=not clear,key=f'ws_new_{rev}'):
            st.session_state['research_project']=ws.new_project(demo=False);clear_staged();refresh()

def save_external(config,result):
    p=project();st.markdown('**Save this run to research project**')
    name=st.text_input('Snapshot name',value='Full-cell run',key='ws_external_name')
    if st.button('Save exact configuration + results',key='ws_external_save'):
        def save():
            s=ws.add_scenario(p,name,config)
            try:return ws.record_run(p,s,result)
            except Exception:p['scenarios'].remove(s);raise
        if message(save):st.success('Saved to project workspace. Export project JSON before closing.')
