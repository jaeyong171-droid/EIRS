"""Native Streamlit UI; no localhost API or persistent upload storage."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import base64, json, io, threading
import streamlit as st
import pandas as pd
import numpy as np
import fullcell, calibration, core, pulse, ciet, advanced, mechanism, uncertainty, porous, transient, benchmark, ciet_verify, dimensionless, sensitivity
from pathlib import Path
import ui_helpers as ui
import workspace_ui as workui
import experimental_ui as experimentui
st.set_page_config(page_title='Interface Research Studio',layout='wide')
ROOT=Path(__file__).resolve().parent
# Matplotlib pyplot in inherited engines is global; serialize those calls across sessions.
@st.cache_resource
def plot_lock():return threading.RLock()

def csv_download(name,d,key):st.download_button(name,d.to_csv(index=False),name+'.csv','text/csv',key=key)
def text_file(f):
    if f is None:raise ValueError('Upload a file first.')
    b=f.getvalue()
    if len(b)>5_000_000:raise ValueError('File exceeds 5 MB limit')
    for enc in ('utf-8-sig','cp949','utf-16'):
        try:return b.decode(enc)
        except UnicodeError:pass
    raise ValueError('Unsupported text encoding')
def config_editor(key,default):
    return ui.editor(key,default)
def show_result(r):
    for k in ('notes','note','warnings'):
        if r.get(k):st.write(r[k])
    overview,tables,export=st.tabs(['Plots / 그래프','Parameters & diagnostics','Export / 저장'])
    with overview:
        if r.get('plot'):st.image(base64.b64decode(r['plot']))
        for k,v in r.get('plots',{}).items():st.image(base64.b64decode(v),caption=k)
        if not r.get('plot') and not r.get('plots'):st.caption('No plot for this analysis. See Parameters & diagnostics.')
    with tables:
        for k in ('summary','rows','detail_rows','parameters','diagnostics','comparison','profile','candidates','discrimination','information'):
            v=r.get(k)
            if v is None or (isinstance(v,(list,dict)) and not v):continue
            st.subheader(k.replace('_',' ').title());st.dataframe(pd.DataFrame(v) if isinstance(v,list) else pd.DataFrame([v]) if isinstance(v,dict) else v)
    with export:
        for k,v in r.get('downloads',{}).items():st.download_button(k,v,k,'text/csv',key='legacy_'+k)
        if not r.get('downloads'):st.caption('No CSV export for this result.')
def store(key,fn):
    try:
        with st.spinner('Calculating… / 계산 중'):
            st.session_state[key]=fn()
    except Exception as e:
        st.session_state.pop(key,None);st.error(str(e))
def legacy_run(fn,req):
    with plot_lock():return fn(req)

page=ui.nav()
if page=='Research guide':
    ui.home()
    st.stop()
if page=='Research workspace':
    workui.render()
    st.stop()
if page=='Experiment to material':
    experimentui.render()
    st.stop()
st.caption('EIRS · v0.15.3 | '+ui.DESCRIPTIONS[page])
if page=='Global sensitivity · v0.15':
    st.header('Global sensitivity and interaction screening')
    st.warning('Independent hypothetical distributions; no causal attribution or universal ranking. Small N is screening only. Negative or >1 estimates are retained; no confidence interval is implied by scramble SD. Full-cell engine remains unchanged; ECIT is approximate.')
    scenario=st.selectbox('Synthetic reference scenario',['horizon','cutoff'])
    tab1,tab2,tab3=st.tabs(['① Example results','② Custom screening','③ Verification'])
    def sens_display(r,tag):
        d=r['indices']; st.caption('예비 민감도 분석 · independent prior ranges')
        with st.expander('Run summary & metric availability'):st.json(r['summary']);st.dataframe(r['status'])
        if not d.empty:
            metric=st.selectbox('Response',d.metric.unique(),key=tag+'_metric');sel=d[d.metric==metric].sort_values('ST_mean',ascending=False);st.caption(sensitivity.METRICS[metric]);st.bar_chart(sel.set_index('factor')[['S1_mean','ST_mean']]);st.dataframe(sel);st.caption('Compare scramble SD and ST_half_delta before interpreting a ranking. ST−S1 includes interactions of all orders, not a pairwise contribution. Cutoff capacities are time-window capacities, not total cell capacity.')
        with st.expander('All sampled inputs and outcomes'):st.dataframe(r['samples'])
        csv_download('Sensitivity indices',d,tag+'_indices');csv_download('All design samples',r['samples'],tag+'_samples');csv_download('Per-scramble indices',r['replicates'],tag+'_reps');csv_download('Metric availability',r['status'],tag+'_status');st.download_button('Configuration JSON',json.dumps(r['config'],indent=2),'config.json','application/json',key=tag+'_config');st.download_button('Factor priors JSON',json.dumps(r['factors'],indent=2),'factors.json','application/json',key=tag+'_factors')
    with tab1:
        path=ROOT/'verification/sensitivity_v015'/scenario
        rr={k:pd.read_csv(path/(k+'.csv')) for k in ('indices','samples','status','replicates')};rr.update({k:json.loads((path/(k+'.json')).read_text()) for k in ('config','factors','summary')});sens_display(rr,'sens_demo_'+scenario)
    with tab2:
        base,f=sensitivity.demo(scenario)
        base,config_key=workui.module_config(page,'sens_cfg_'+scenario,base)
        with st.form('sens_form'):
            cfg=config_editor(config_key,base);factors=ui.factor_editor('sens_priors_'+scenario,f,sensitivity.ALLOWED);m=st.selectbox('Base points per scramble',[8,16],index=1);seed=st.number_input('Seed',min_value=0,max_value=2147483647,value=20261127,step=1);confirm=st.checkbox('I understand independent priors, model limits and screening precision');go=st.form_submit_button('Run screening (two independent scrambles)',type='primary')
        def run_sens():
            if not confirm:raise ValueError('Confirm scope and assumptions')
            p=json.loads(cfg);ff=json.loads(factors);q=fullcell.config(p)
            if len(ff)>8 or max(q['nx'],q['nr'])>8 or q['ns']>4 or q['duration_s']/q['dt_s']>16:raise ValueError('Interactive limit: 8 factors, 8 electrode/radial cells, 4 separator cells, 16 nominal steps. Larger jobs via CLI.')
            bar=st.progress(0);r=sensitivity.analyze(p,ff,int(np.log2(m)),2,int(seed),lambda a,b:bar.progress(a/b));return r
        if go:store('sens_custom_'+scenario,run_sens)
        if 'sens_custom_'+scenario in st.session_state:sens_display(st.session_state['sens_custom_'+scenario],'sens_custom_'+scenario)
    with tab3:
        d=pd.read_csv(ROOT/'verification/sensitivity_v015/checks.csv');st.dataframe(d)
        if st.button('Re-run analytic test suite'):store('sens_audit',sensitivity.self_test)
        if 'sens_audit' in st.session_state:st.dataframe(st.session_state.sens_audit)
        st.caption('Jansen estimators with independently scrambled 2d-dimensional Sobol nets. Analytic additive and Ishigami tests do not validate the full-cell physics.')
elif page=='Dimensionless design · v0.14':
    st.header('Dimensionless design and similarity')
    st.warning('Research screening, not validated universal design rules. Linear effectiveness is not discharge capacity. ECIT still uses erfc; physical validity must be assessed independently.')
    a,b,c=st.tabs(['Full-cell dimensionless groups','Linear conductivity requirement','Nonlinear and similarity audit'])
    with a:
        base,config_key=workui.module_config(page,'dim_cfg',fullcell.defaults())
        with st.form('dim_groups_form'):
            cfg=config_editor(config_key,base);go=st.form_submit_button('Calculate dimensionless groups')
        if go:store('dim_groups',lambda:dimensionless.groups(json.loads(cfg)))
        if 'dim_groups' in st.session_state:
            d=st.session_state.dim_groups;st.dataframe(d);csv_download('dimensionless_groups',d,'dim_groups_csv')
        st.caption('Initial-state groups, absolute current demand. Pi_ohm and Pi_salt are characteristic scales, not actual voltage or concentration loss. Separator has no reaction source. Fo_e and Fo_s include the chosen operating time. See README_v0.14.md for definitions.')
    with b:
        with st.form('dim_linear_form'):
            x,y,z=st.columns(3);j=x.number_input('Volumetric j0 (mA/cm³)',.0001,100000.,100.);L=y.number_input('Coating thickness (µm)',1.,500.,70.);eps=z.number_input('Porosity',.03,.9,.3);tau=x.number_input('Tortuosity factor',1.,30.,3.);T=y.number_input('Temperature (°C)',-40.,80.,25.);target=z.number_input('Target current effectiveness',.02,.999,.9,step=.01);go=st.form_submit_button('Calculate linear criterion')
        if go:store('dim_linear',lambda:dimensionless.linear_requirement(j,L,eps,tau,T,target))
        if 'dim_linear' in st.session_state:st.json(st.session_state.dim_linear)
        st.caption('Equipotential solid, uniform salt, small overpotential, frozen stoichiometry, voltage control. Not an absolute performance criterion: reducing kinetics can improve relative effectiveness while reducing absolute current.')
    with c:
        p=ROOT/'verification/dimensionless_v014';d=pd.read_csv(p/'frozen_results.csv');checks=pd.read_csv(p/'checks.csv')
        if st.button('Re-run frozen-state audit'):store('dim_frozen',dimensionless.frozen_audit)
        if 'dim_frozen' in st.session_state:d,checks=st.session_state.dim_frozen
        st.dataframe(checks);sel=st.selectbox('Thiele modulus',sorted(d.phi.unique()),index=3);st.dataframe(d[(d.phi==sel)&(d.L_um==70)]);csv_download('frozen_results',d,'dim_frozen_csv')
        model=st.selectbox('Similarity law',['BV','ECIT']);
        if st.button('Re-run full-cell similarity'):store('dim_similarity',lambda:dimensionless.similarity(model))
        if 'dim_similarity' in st.session_state:
            r=st.session_state.dim_similarity;st.dataframe(r['checks']);st.line_chart(r['curve'],x='t_star',y=['base_V','scaled_V']);st.line_chart(r['profile'],x='x_star',y=['base_salt','scaled_salt']);st.json(r['configs']);st.write(r['warnings']);csv_download('similarity_curve',r['curve'],'dim_curve');csv_download('similarity_profile',r['profile'],'dim_profile')
        else:st.caption('Bundled audit results shown; rerun locally for independent reproducibility.')
elif page=='CIET equation verification · v0.13':
    st.header('CIET equation verification')
    st.warning('Numerical verification of symmetric flat-DOS normal ECIT only. Exact quadrature is a reference for the limiting kernel, not full CIET or experimental validation. The existing cell and fitting engines still use erfc.')
    st.caption('Bazant Faraday Discussions 2023, DOI 10.1039/D3FD00108C, Eqs. 66–72, 158–162. Positive eta and current are anodic.')
    tab1,tab2,tab3=st.tabs(['Exact vs erfc','Reference j0 normalization','Reproducible audit'])
    with tab1:
        with st.form('audit_curve_form'):
            a,b,c=st.columns(3)
            tc=a.number_input('Temperature (°C)',-40.,80.,25.);lam=b.number_input('Lambda (eV)',.03,2.,.14,step=.01);th=c.number_input('Li filling fraction',.01,.99,.5,step=.01)
            act=a.number_input('Li activity (dimensionless)',.01,10.,1.);w=b.number_input('Adsorption w (eV)',-.3,.3,0.,step=.01);bar=c.number_input('Effective barrier (eV)',0.,1.,.05,step=.01)
            scale=a.number_input('Reference scale (A)',1e-8,1000.,.02,format='%.8f');limit=b.number_input('Overpotential range ±mV',1.,500.,150.);go=st.form_submit_button('Compare exact and approximate curves')
        if go:store('ciet13_curve',lambda:ciet_verify.curve(tc,th,act,lam,w,bar,scale,limit))
        if 'ciet13_curve' in st.session_state:
            d=st.session_state.ciet13_curve
            st.metric('Maximum partial-rate relative error (%)',f'{d.partial_rel_error_pct.max():.3g}')
            st.line_chart(d,x='eta_mV',y=['exact_I_A','approx_I_A']);st.line_chart(d,x='eta_mV',y='partial_rel_error_pct');st.dataframe(d);csv_download('ciet_curve',d,'ciet13_curve_csv')
            st.caption('Relative errors at very small partial rates can be large. Normal/strict eta screens are heuristics, not proof of ET limitation. beta_red/ox and coupling remain unknown.')
    with tab2:
        st.info('Anchor j0 at 25 °C and a fixed filling fraction and activity. Hold the resulting scale fixed when changing temperature. Matched j0 deliberately removes initial kinetic magnitude differences.')
        with st.form('ref_j0_form'):
            a,b,c=st.columns(3);model=a.selectbox('Limiting law',['ECIT','ICET']);j0=b.number_input('Measured reference j0 (mA/cm³)',.0001,100000.,100.);th0=c.number_input('Reference theta',.01,.99,.5)
            a0=a.number_input('Reference Li activity',.01,10.,1.);l0=b.number_input('Lambda (eV)',.03,2.,.14,step=.01);w0=c.number_input('w (eV)',-.3,.3,0.,step=.01);b0=a.number_input('Barrier (eV)',0.,1.,.05,step=.01);alpha=b.number_input('ICET alpha',.1,.9,.5,step=.05);go2=st.form_submit_button('Calculate fixed reference scale')
        if go2:store('ciet13_norm',lambda:ciet_verify.normalization(j0,th0,a0,l0,w0,b0,model,alpha))
        if 'ciet13_norm' in st.session_state:
            patch,d=st.session_state.ciet13_norm;st.line_chart(d,x='T_C',y=['ref_j0_mAcm3','matched_j0_mAcm3']);st.line_chart(d,x='T_C',y=['reference_j_50mV_mAcm3','matched_j_50mV_mAcm3']);st.dataframe(d);csv_download('normalization',d,'ciet13_norm_csv');st.json(patch)
            st.download_button('Download electrode config patch',json.dumps(patch,indent=2),'reference_scale_patch.json','application/json')
            st.caption('Merge patch into positive/negative electrode config or single electrode config; do not overwrite geometry/OCP/initial theta. Existing model uses erfc or ICET, not exact quadrature. Calibration of j0 itself requires matched mode in v0.11.')
    with tab3:
        st.caption('440 kernel points, 135 ECIT state points, ICET limit checks and a noiseless fit-bias demo. All generated data are synthetic.')
        if st.button('Run full CIET audit'):store('ciet13_audit',lambda:(*ciet_verify.audit(),ciet_verify.fit_bias_demo()))
        if 'ciet13_audit' in st.session_state:
            d,s,c,n,b=st.session_state.ciet13_audit;st.dataframe(c);st.dataframe(d.groupby('lambda_eV').abs_error_pct.agg(['median','max']));st.dataframe(b)
            for name,v in [('kernel_grid',d),('state_grid',s),('checks',c),('normalization',n),('synthetic_fit_bias',b)]:csv_download(name,v,'ciet13_audit_'+name)
        else:
            st.dataframe(pd.read_csv(ROOT/'verification/ciet_v013/checks.csv'));st.caption('Bundled test results from build environment; rerun locally to verify your installation.')
elif page=='Independent BV–DFN benchmark · v0.12':
    st.header('Independent BV–DFN benchmark')
    st.warning('Research verification only. User-run v0.12 synthetic benchmark passed four screens. Re-run in your own environment. BV only; a successful screen does not validate CIET or real battery predictions.')
    st.json(benchmark.versions())
    case=st.selectbox('Synthetic benchmark case',list(benchmark.CASES))
    factor=st.selectbox('PyBaMM mesh multiplier',[1,2,3],index=1)
    cfg=benchmark.scenario(case)
    with st.expander('Exact input configuration'):
        st.json(cfg)
    if st.button('Run EIRS analytical / conservation checks'):
        store('benchmark_checks',benchmark.local_checks)
    if st.button('Run separate EIRS spatial and temporal convergence'):
        store('benchmark_convergence',benchmark.convergence)
    if st.button('Run EIRS vs PyBaMM'):
        store('benchmark_compare',lambda:benchmark.compare(cfg,factor))
    if 'benchmark_checks' in st.session_state:
        d=st.session_state.benchmark_checks;st.dataframe(d);csv_download('local_checks',d,'bc0')
    if 'benchmark_convergence' in st.session_state:
        d=st.session_state.benchmark_convergence;st.dataframe(d);csv_download('convergence',d,'bc1')
    if 'benchmark_compare' in st.session_state:
        r=st.session_state.benchmark_compare;s=r['summary'];status=s['status']
        (st.success if status=='screen_pass' else st.warning)(status)
        st.json(s)
        if 'curve' in r:
            st.line_chart(r['curve'],x='time_s',y=['EIRS_V','PyBaMM_V']);st.line_chart(r['curve'],x='time_s',y='error_mV')
        if 'PyBaMM_salt_M' in r['profile']:
            for a,b in [('salt_M','PyBaMM_salt_M'),('surface_theta','PyBaMM_surface_theta'),('reaction_mAcm3','PyBaMM_reaction_mAcm3')]:st.line_chart(r['profile'],x='x_um',y=[a,b])
        for k in ('mapping','history','profile','curve'):
            if k in r:st.dataframe(r[k]);csv_download('benchmark_'+k,r[k],'bc_'+k)
        st.download_button('Benchmark metadata',json.dumps(s,indent=2),'benchmark_summary.json','application/json')
    st.caption('Screen thresholds are provisional engineering criteria, not a literature standard. Re-run at finer meshes before declaring numerical agreement.')
elif page=='Full-cell simulation · v0.10':
    st.header('Full-cell simulation');st.info('Positive current = charge. Both electrode OCPs refer to Li/Li+. Default parameters are synthetic, not a calibrated NCM811/graphite model.')
    base,config_key=workui.module_config(page,'full_config',fullcell.defaults())
    with st.form('fullcell_form'):
        cfg=config_editor(config_key,base)
        a,b=st.columns(2);ocpn=a.file_uploader('Negative OCP CSV (optional)',type=['csv'],key=config_key+'_n_ocp');ocpp=b.file_uploader('Positive OCP CSV (optional)',type=['csv'],key=config_key+'_p_ocp');run=st.form_submit_button('Simulate full cell',type='primary')
    def runfull():
        p=json.loads(cfg)
        for side,f in [('negative',ocpn),('positive',ocpp)]:
            if f:p.setdefault(side,{})['ocp_csv']=text_file(f)
        if float(p.get('duration_s',600))/float(p.get('dt_s',10))>600 or max(int(p.get('nx',8)),int(p.get('nr',8)))>24:raise ValueError('Interactive mode: ≤600 steps and ≤24 electrode/radial cells. Larger jobs: run fullcell.py locally.')
        result=fullcell.solve(p)
        st.session_state['full_run_config']=p
        return result
    if run:store('full',runfull)
    if 'full' in st.session_state:
        s,d,p,rad,w=st.session_state.full
        st.subheader('Results / 계산 결과')
        st.caption('Last submitted run · 아래 결과는 마지막 실행 기준입니다. 입력값을 변경했다면 다시 실행하세요.')
        a,b,c=st.columns(3)
        a.metric('Final voltage (V)',f"{s['final_voltage_V']:.4f}")
        b.metric('Transferred capacity (mAh/cm²)',f"{s['capacity_mAhcm2']:.4f}")
        c.metric('Elapsed (s)',f"{s['elapsed_s']:.1f}")
        st.write('Stop reason: '+s['stop_reason'])
        for msg in w:st.warning(msg)
        overview,spatial,diagnostics=st.tabs(['Overview / 전압·용량','Inside the cell / 공간 분포','Diagnostics & export'])
        with overview:
            st.markdown('**Voltage vs. time**');st.line_chart(d,x='time_s',y='voltage_V')
            st.markdown('**Voltage vs. transferred capacity**');st.line_chart(d,x='capacity_mAhcm2',y='voltage_V')
            st.markdown('**Mean electrode stoichiometry**');st.line_chart(d,x='time_s',y=['theta_negative','theta_positive'])
        with spatial:
            st.caption('Final valid state; negative collector → positive collector.')
            for title,ys in [('Electrolyte salt (M)','salt_M'),('Current distribution (mA/cm²)',['ionic_mAcm2','electronic_mAcm2']),('Volumetric reaction (mA/cm³)','reaction_mAcm3'),('Particle surface stoichiometry','surface_theta')]:
                st.markdown('**'+title+'**');st.line_chart(p,x='x_um',y=ys)
            with st.expander('Particle radial profiles'):st.dataframe(rad)
        with diagnostics:
            st.json(s);csv_download('history',d,'fh');csv_download('profiles',p,'fp');csv_download('radial',rad,'fr')
            if 'full_run_config' in st.session_state:
                st.download_button('Download exact run configuration',json.dumps(st.session_state.full_run_config,indent=2),'fullcell_run.json','application/json',key='full_run_config_dl')
                with st.expander('Exact submitted configuration'):st.json(st.session_state.full_run_config)
        if 'full_run_config' in st.session_state:workui.save_external(st.session_state.full_run_config,st.session_state.full)
elif page=='Calibration & holdout · v0.11':
    st.header('Experimental calibration & independent prediction');st.write('Fit 1–3 selected log-scale multipliers using training curves only. Holdout curves must be independently acquired and share the configured starting electrode states and temperature. Use one constant-current segment per CSV.')
    with st.expander('CSV format and synthetic examples'):
        st.code('time_s,voltage_V,current_mAcm2,sigma_V\n0,3.80,1,0.005\n10,3.81,1,0.005',language='text');st.caption('At least 4 samples per curve; t=0 after current onset. sigma_V optional (default assumed 5 mV).')
        for name in ('synthetic_train_1.csv','synthetic_holdout_2.csv','synthetic_config.json'):
            st.download_button(name,(ROOT/'examples'/name).read_bytes(),name,key='cal_example_'+name)
    base,config_key=workui.module_config(page,'cal_cfg',fullcell.defaults())
    with st.form('cal_form'):
        demo=st.checkbox('Use synthetic 1.5× positive j0 demo',value=config_key=='cal_cfg',key=config_key+'_demo');cfg=config_editor(config_key,base);a,b=st.columns(2);cn=a.file_uploader('Negative OCP CSV (optional)',type=['csv'],key=config_key+'_n_ocp');cp=b.file_uploader('Positive OCP CSV (optional)',type=['csv'],key=config_key+'_p_ocp');tr=st.file_uploader('Training CSV files',type=['csv'],accept_multiple_files=True,key=config_key+'_train');ho=st.file_uploader('Independent holdout CSV files',type=['csv'],accept_multiple_files=True,key=config_key+'_holdout');keys=st.multiselect('Parameters to fit',sorted(calibration.ALLOWED),default=['positive.j0_mAcm3'],max_selections=3,key=config_key+'_keys');confirmed=st.checkbox('Confirm matched initial conditions / independently held-out curves',key=config_key+'_confirmed');run=st.form_submit_button('Calibrate and validate')
    def calrun():
        if demo:b,cs=calibration.demo()
        else:
            if not confirmed:raise ValueError('Confirm independent holdout and matched conditions')
            b=json.loads(cfg)
            for side,f in [('negative',cn),('positive',cp)]:
                if f:b.setdefault(side,{})['ocp_csv']=text_file(f)
            if max(int(b.get('nx',8)),int(b.get('nr',8)))>16:raise ValueError('Cloud calibration: max 16 electrode/radial cells')
            cs=[calibration.read_curve(text_file(f),f.name,role) for fs,role in [(tr,'train'),(ho,'holdout')] for f in fs]
            if any(len(c['time'])>1000 for c in cs):raise ValueError('Cloud mode: at most 1000 observations/curve')
            if any(c['time'][-1]/float(b.get('dt_s',10))>300 for c in cs):raise ValueError('Cloud calibration: maximum 300 nominal steps per curve; adjust dt and verify convergence locally.')
        return calibration.calibrate(b,cs,keys)
    if run:store('cal',calrun)
    if 'cal' in st.session_state:
        r=st.session_state.cal;st.dataframe(r['parameters']);st.dataframe(r['metrics']);st.json(r['diagnostics'])
        for w in r['warnings']:st.warning(w)
        for name,g in r['curves'].groupby('curve') if len(r['curves']) else []:
            st.subheader(name+' · '+g.role.iloc[0]);st.line_chart(g,x='time_s',y=['measured_V','baseline_V','predicted_V']);st.line_chart(g,x='time_s',y='residual_mV')
        csv_download('calibration_parameters',r['parameters'],'cp');csv_download('holdout_metrics',r['metrics'],'cm');csv_download('curve_predictions',r['curves'],'cc');st.download_button('Calibrated configuration',json.dumps(r['config'],indent=2),'calibrated_config.json','application/json')
else:
    st.header(ui.LABELS[page]);st.caption('Inherited numerical engines; Streamlit controls are new. Use matched experimental conditions and independently validate physical assignments.')
    req={};f=None;files=None;fn=None;raw_json=None;kind='default';sample_text=None
    if page=='EIS / DRT / TLM':
        st.info('Input: frequency (Hz), real Z (Ω), imaginary Z (Ω). Choose sign convention explicitly. A fitted arc is not automatically SEI or Rct.')
        source=st.radio('Data source',['Upload experimental file','Try synthetic example']+(['Use normalized import'] if 'imported_eis' in st.session_state else []),horizontal=True,key='eis_source')
        if source=='Try synthetic example':
            sample_text=(ROOT/'examples/synthetic_eis.csv').read_text();st.caption('Synthetic example: two R–CPE arcs plus series resistance; not experimental data.')
        elif source=='Use normalized import':
            imp=st.session_state['imported_eis'];sample_text=imp['text'];st.caption('Normalized snapshot: '+imp['meta']['filename']+' · actual Im(Z), Ω')
        else:f=st.file_uploader('Upload EIS CSV / TXT / TSV',type=['csv','txt','tsv'])
        st.download_button('Example CSV / input format',(ROOT/'examples/synthetic_eis.csv').read_bytes(),'synthetic_eis.csv','text/csv',key='eis_template')
        raw=sample_text
        if f is not None:
            try:raw=text_file(f)
            except ValueError as exc:st.error(str(exc))
        if raw:
            with st.expander('Preview input (first 8 lines)'):st.code('\n'.join(raw.splitlines()[:8]),language='text')
        req['models']=st.multiselect('Analysis methods',['EEC','EEC+W','Lin-KK','DRT','TLM simple','TLM external','TLM distributed','Blocking','Blocking + HF arc'],default=['EEC'] if sample_text else ['EEC+W'])
        req['minus']=False if source=='Use normalized import' else st.checkbox('Third column is −Im(Z)',help='Leave unchecked if capacitive imaginary impedance is stored as a negative value.')
        with st.expander('Frequency range & DRT settings'):
            a,b=st.columns(2);req['fmax']=a.number_input('Max frequency (Hz)',value=1000000.);req['fmin']=b.number_input('Min frequency (Hz)',value=.1);req['alpha']=st.number_input('DRT alpha',value=.01,min_value=.000001,format='%.6f')
        fn=core.eis_analysis;kind=source
    elif page=='Arrhenius':
        raw=st.radio('Input',['Raw EIS multiple temperatures','Resistance CSV'])=='Raw EIS multiple temperatures';kind='raw' if raw else 'resistance';req['symmetric']=st.checkbox('Equilibrium identical symmetric electrodes: R/2');fn=core.arrhenius_dispatch
        if raw:
            files=st.file_uploader('Files with same prefix and _25.csv etc.',type=['csv','txt','tsv'],accept_multiple_files=True);req.update(mode='raw',branch=st.selectbox('Resistance component',['slow','fast','sum']),model=st.selectbox('Circuit',['EEC+W','EEC']),minus=st.checkbox('Third column is −Im(Z)'),fmax=st.number_input('Maximum Hz',value=1e6),confirmed=st.checkbox('Same composition, electrode, SOC and protocol'))
        else:f=st.file_uploader('CSV: T_C,Rct_ohm',type=['csv'])
    elif page=='CA / Pulse':
        st.info('Use one continuous time segment with explicit time and current units. The current is not automatically separated into Faradaic and capacitive contributions.')
        source=st.radio('Data source',['Upload experimental file','Try synthetic example']+(['Use normalized import'] if 'imported_ca' in st.session_state else []),horizontal=True,key='ca_source')
        if source=='Try synthetic example':sample_text=(ROOT/'examples/synthetic_ca.csv').read_text()
        elif source=='Use normalized import':
            imp=st.session_state['imported_ca'];sample_text=imp['text'];st.caption('Normalized snapshot: '+imp['meta']['filename']+' · time s, current A')
        else:f=st.file_uploader('IVIUM CSV/TXT/XLSX',type=['csv','txt','xlsx'])
        st.download_button('Example CA CSV',(ROOT/'examples/synthetic_ca.csv').read_bytes(),'synthetic_ca.csv','text/csv',key='ca_template');fn=pulse.analyze;kind=source
        for k,label in [('lo','Start time (s)'),('hi','End time (s)'),('e','Applied WE potential (V)'),('ocp','Equilibrium potential (V)'),('rs','Rs (Ω)'),('capacity','Capacity (mAh)')]:req[k]=st.text_input(label,value='')
    elif page=='Kinetic fitting':
        f=st.file_uploader('CSV: T_C,eta_mV,I_A or Rct_ohm',type=['csv']);req['kind']=st.radio('Data',['current','resistance']);req['models']=st.multiselect('Models',['BV','MHC','CIET-inspired'],default=['BV','MHC']);req['symmetric']=st.checkbox('Identical symmetric electrodes at equilibrium (R only)');fn=core.kinetic_analysis
    elif page=='CIET / Global fitting':
        kind=st.selectbox('Mode',['ECIT / ICET simulation','Literature CIET fit','Global MHC']);fn={'ECIT / ICET simulation':ciet.simulate,'Literature CIET fit':ciet.fit,'Global MHC':advanced.global_fit}[kind]
        if kind=='ECIT / ICET simulation':raw_json=ui.editor('ciet_sim',dict(T_C=25,theta=.5,a_Li=1,lambda_eV=.14,w_ads_eV=0,barrier_eV=.05,scale_A=.02,alpha=.5,eta_limit_mV=150))
        else:
            f=st.file_uploader('CSV: group,T_C,eta_mV,I_A,sigma (CIET also theta,a_Li)',type=['csv']);req['confirmed']=st.checkbox('Corrected Faradaic current, activity and filling fraction verified');req['kind']='current'
    elif page=='Model discrimination / UQ':
        kind=st.selectbox('Mode',['Design','Bootstrap','Rion range']);fn={'Design':mechanism.design,'Bootstrap':uncertainty.analyze,'Rion range':mechanism.rion_range}[kind]
        if kind=='Rion range':raw_json=ui.editor('rion_range',dict(blocking_Rion_single_ohm=[200,220],blocking_k_mScm=[.3,.35],lib_k_mScm=[8,10],structure_multiplier=[.8,1.2]));req['matched']=st.checkbox('Same electrode and comparable temperature')
        else:
            f=st.file_uploader('CSV: group,T_C,eta_mV,I_A,sigma[,cell_id]',type=['csv']);req['confirmed']=st.checkbox('Matched conditions, corrected currents and validated limits');req['sigma_A']=st.number_input('Assumed SD if absent (A)',min_value=1e-9,value=1e-5,format='%.8f');req.update(eta_min_mV=st.number_input('Min eta (mV)',value=-150.),eta_max_mV=st.number_input('Max eta (mV)',value=150.),max_abs_I_A=st.number_input('Max abs current (A)',value=.05,min_value=.000001,format='%.6f'))
            if kind=='Design':req.update(candidate_T_C=[0,25,45],eta_step_mV=10)
            else:req.update(draws=st.selectbox('Draws',[20,50,100]),bootstrap=st.selectbox('Bootstrap type',['parametric','cell']))
    else:
        kind=st.radio('Mode',['Frozen-state porous','Transient single electrode']);fn=porous.analyze if kind.startswith('Frozen') else transient.analyze;raw_json=ui.editor('single_'+kind,dict(model='ECIT',mode='galvanostatic',current_mAcm2=1,eta_mV=50,thickness_um=70,concentration=True,T_C=25,kappa_mScm=9,porosity=.3,tortuosity=3,j0_mAcm3=100,theta=.5,lambda_eV=.25,duration_s=600,dt_s=10))
    def runlegacy():
        if raw_json is not None:req.update(json.loads(raw_json))
        if sample_text is not None:req['text']=sample_text
        if page=='EIS / DRT / TLM' and not req['models']:raise ValueError('Choose at least one analysis method.')
        if page in ('EIS / DRT / TLM','CA / Pulse') and sample_text is None and f is None:raise ValueError('Upload a file or select the synthetic example.')
        if files is not None:req['files']=[dict(name=x.name,text=text_file(x)) for x in files]
        elif f is not None:
            if f.name.lower().endswith('.xlsx'):
                if len(f.getvalue())>5_000_000:raise ValueError('File exceeds 5 MB')
                req['xlsx']=base64.b64encode(f.getvalue()).decode()
            else:req['text']=text_file(f)
        return legacy_run(fn,req)
    result_key='legacy_'+page+'_'+str(kind)
    if st.button('Run analysis',type='primary'):store(result_key,runlegacy)
    if result_key in st.session_state:
        st.caption('Last submitted run · 입력 변경 후 다시 실행하세요.')
        r=st.session_state[result_key];show_result(r)
        if 'lower' in r:st.json(r)
