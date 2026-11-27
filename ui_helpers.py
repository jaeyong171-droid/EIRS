"""Native Streamlit presentation helpers. Numerical engines are unchanged."""
import copy, json
import pandas as pd
import streamlit as st

GROUPS = {
    'Home · 시작': ['Research guide'],
    'Project · 연구 프로젝트': ['Research workspace'],
    '1 · Experimental data / 실험 분석': ['Experiment to material','EIS / DRT / TLM','Arrhenius','CA / Pulse'],
    '2 · Reaction kinetics / 반응 속도론': ['Kinetic fitting','CIET / Global fitting','Model discrimination / UQ'],
    '3 · Cell simulation / 전지 시뮬레이션': ['Full-cell simulation · v0.10','Single-electrode simulation','Calibration & holdout · v0.11'],
    '4 · Electrolyte design / 전해액 설계': ['Dimensionless design · v0.14','Global sensitivity · v0.15'],
    '5 · Verification / 검증': ['Independent BV–DFN benchmark · v0.12','CIET equation verification · v0.13'],
}
LABELS = {'Experiment to material':'Import & register / 데이터 → 물성','Research workspace':'Research workspace / 연구 프로젝트','Research guide':'Start here · 연구 안내','EIS / DRT / TLM':'Impedance · EIS / DRT / TLM','Arrhenius':'Activation energy · Arrhenius','CA / Pulse':'Current transient · CA / Pulse','Kinetic fitting':'BV / MHC fitting','CIET / Global fitting':'CIET and global fitting','Model discrimination / UQ':'Model selection and uncertainty','Full-cell simulation · v0.10':'Full-cell simulation','Single-electrode simulation':'Single-electrode simulation','Calibration & holdout · v0.11':'Calibration & independent prediction','Dimensionless design · v0.14':'Dimensionless design criteria','Global sensitivity · v0.15':'Global sensitivity','Independent BV–DFN benchmark · v0.12':'PyBaMM benchmark','CIET equation verification · v0.13':'CIET equation audit'}
DESCRIPTIONS = {'Experiment to material':'원본 열·단위 확인, 물성 변환, 프로젝트 등록','EIS / DRT / TLM':'임피던스 원본 → 저항 분리 및 KK/DRT/TLM 분석','Arrhenius':'온도별 EIS 또는 저항 → 겉보기 활성화 에너지','CA / Pulse':'시간–전류 원본 → 전하량 및 선택 구간 분석 (Faradaic 전류 분리 아님)','Kinetic fitting':'과전압–전류/평형 저항 → BV/MHC 경쟁 모델','CIET / Global fitting':'활동도·점유율을 포함한 CIET 극한 모델','Model discrimination / UQ':'가설 구분, 불확실성, 기공 저항 범위','Full-cell simulation · v0.10':'전극·전해액 물성 → 정전류 전압·농도·반응 분포','Single-electrode simulation':'단일 전극의 정적 또는 시간 의존 응답','Calibration & holdout · v0.11':'학습 곡선으로 보정하고 독립 곡선으로 검증','Dimensionless design · v0.14':'무차원수 및 선형 반응 활용도 기준','Global sensitivity · v0.15':'가정한 물성 범위 내 민감도와 상호작용','Independent BV–DFN benchmark · v0.12':'동일 조건의 PyBaMM 교차검증','CIET equation verification · v0.13':'정확 적분 및 erfc 근사 비교'}

def nav():
    group=st.sidebar.radio('Research workflow',list(GROUPS),key='nav_group')
    pages=GROUPS[group]
    page=st.sidebar.radio('Choose a task',pages,format_func=lambda x:LABELS[x],key='nav_module_'+str(list(GROUPS).index(group))) if len(pages)>1 else pages[0]
    st.sidebar.divider()
    st.sidebar.radio('Input mode / 입력 방식',['Guided form','Advanced JSON'],key='input_mode',help='Guided form: units and fields. Advanced JSON: original configuration editor.')
    with st.sidebar.expander('Research scope & data privacy'):
        st.caption('Synthetic defaults; not a calibrated predictor. Cloud uploads are processed remotely. Do not upload unpublished data to a public app.')
    return page

def jump(page):
    for i,(group,pages) in enumerate(GROUPS.items()):
        if page in pages:
            st.session_state['nav_group']=group
            st.session_state['nav_module_'+str(i)]=page
            return

def home():
    st.title('Electrochemical Interface Research Studio')
    st.markdown('**실험 데이터에서 전해액 설계 기준까지** · Research prototype v0.15.3')
    st.info('처음이라면 Full-cell simulation의 합성 기본값으로 시작하세요. 실험 데이터가 있다면 Experimental data에서 원본을 분석하세요. 프로젝트에서 물성을 등록하고 저장한 조건을 분석 모듈에 전달할 수 있습니다.')
    a,b,c=st.columns(3)
    st.button('Open research workspace / 프로젝트 시작',on_click=jump,args=('Research workspace',),type='primary',use_container_width=True)
    a.button('Import experimental data',on_click=jump,args=('Experiment to material',),use_container_width=True)
    b.button('Simulate a cell',on_click=jump,args=('Full-cell simulation · v0.10',),use_container_width=True)
    c.button('Explore material priorities',on_click=jump,args=('Global sensitivity · v0.15',),use_container_width=True)
    st.divider()
    for group,pages in list(GROUPS.items())[1:]:
        with st.container(border=True):
            st.subheader(group)
            for p in pages:
                st.markdown('**'+LABELS[p]+'** — '+DESCRIPTIONS.get(p,'물성 라이브러리 · 조건 저장 · A/B 비교 · 보고서'))
    st.caption('왼쪽 메뉴에서 연구 목적을 선택하세요. PyBaMM BV–DFN screening은 사용자 PC에서 4개 조건을 통과했으나, CIET 전체 및 실제 전지 예측은 검증되지 않았습니다.')

# Field captions are explicit about units and refer to original model inputs.
FIELDS={
'T_C':('Temperature (°C)','온도'), 'current_mAcm2':('Current density (mA/cm²)','Full cell: + charge, − discharge; single electrode: + delithiation.'), 'duration_s':('Duration (s)','최대 구동 시간'), 'dt_s':('Nominal time step (s)','시간 격자; 별도 수렴성 확인 필요'), 'V_min':('Lower cutoff (V)','하한 전압'), 'V_max':('Upper cutoff (V)','상한 전압'), 'c0_M':('Initial salt concentration (M)','초기 염 농도'), 'kappa_mScm':('Bulk ionic conductivity (mS/cm)','벌크 전해액 전도도; 유효 전도도와 구분'), 'D_bulk_cm2s':('Bulk salt diffusivity (cm²/s)','염 확산계수'), 'tplus':('Li⁺ transference number','전달수; 입력 범위 0–1'), 'chi':('Thermodynamic factor','농도 분극 열역학 인자'), 'separator_um':('Separator thickness (µm)','분리막 두께'), 'separator_porosity':('Separator porosity (fraction)','0–1 분율'), 'separator_tortuosity':('Separator tortuosity factor','경로 굴곡 보정 계수'), 'nx':('Electrode grid cells','각 전극의 두께 방향 격자'), 'nr':('Particle radial shells','입자 반경 방향 격자'), 'ns':('Separator grid cells','분리막 격자'), 'model':('Kinetic law','ECIT/ICET는 극한 근사 모델'), 'scale_mode':('Kinetic normalization','matched: 초기 j₀ 맞춤 / reference: 고정 scale (ECIT/ICET only)'), 'thickness_um':('Coating thickness (µm)','집전체 제외'), 'theta':('Initial Li filling fraction','SOC와 동일하지 않은 점유율'), 'U_ref_V':('Initial reference OCP (V vs Li/Li⁺)','OCP CSV가 없을 때 사용'), 'U_slope_V':('OCP slope (V per θ)','OCP CSV가 없을 때 선형 근사'), 'capacity_mAhcm3':('Volumetric Li capacity (mAh/cm³)','전극 체적 기준; θ 0→1 전체 범위에 해당'), 'radius_um':('Particle radius (µm)','대표 구형 입자 반경'), 'Ds_cm2s':('Solid diffusivity (cm²/s)','활물질 고체 확산계수'), 'j0_mAcm3':('Volumetric exchange current (mA/cm³)','전극 체적 기준; matched mode'), 'porosity':('Porosity (fraction)','공극률 0–1'), 'tortuosity':('Tortuosity factor','κ_eff = κ ε/τ'), 'sigma_Scm':('Effective electronic conductivity (S/cm)','전극 유효 전자전도도'), 'lambda_eV':('Reorganization energy λ (eV)','ECIT only'), 'w_ads_eV':('Adsorption energy w (eV)','ECIT / ICET'), 'barrier_eV':('Effective barrier (eV)','온도 기준 장벽; matched mode에서는 고정 온도에서 상쇄'), 'alpha':('Transfer coefficient α','BV / ICET'), 'a_Li':('Reference Li activity','무차원 활동도'), 'scale_Acm3':('Reference kinetic scale (A/cm³)','reference mode only'), 'eta_mV':('Applied overpotential (mV)','정전압 단일 전극'), 'area_cm2':('Geometric area (cm²)','전극 기하 면적'), 'concentration':('Include concentration polarization','농도 분극 포함'), 'mode':('Control mode','정전압 / 정전류'), 'scale_A':('Reference kinetic scale (A)','기준 전류 scale'), 'eta_limit_mV':('Overpotential limit (mV)','± 과전압 범위')}
SELECTS={'model':['BV','ECIT','ICET','Linear'],'scale_mode':['matched','reference'],'mode':['galvanostatic','potentiostatic']}

def field(container,k,v,key):
    label,help=FIELDS.get(k,(k,'')); args=dict(key=key,help=help or None)
    if k in SELECTS:
        choices=SELECTS[k];return container.selectbox(label,choices,index=choices.index(v),**args)
    if isinstance(v,(list,tuple)) and len(v)==2:
        lo=container.number_input(label+' · min',value=float(v[0]),format='%.6g',key=key+'_lo')
        hi=container.number_input(label+' · max',value=float(v[1]),format='%.6g',key=key+'_hi')
        return [lo,hi]
    if isinstance(v,bool):return container.checkbox(label,value=v,**args)
    if isinstance(v,int) and k in ('nx','nr','ns'):return container.number_input(label,value=v,step=1,**args)
    if isinstance(v,(int,float)):
        tiny=0<abs(v)<.001 or k in ('Ds_cm2s','D_bulk_cm2s','scale_Acm3','scale_A')
        return container.number_input(label,value=float(v),format='%.6e' if tiny else '%.6f',step=float(abs(v)/10 if tiny else .01),**args)
    return container.text_input(label,value=str(v),**args)

def section(p,keys,prefix):
    cols=st.columns(2)
    for i,k in enumerate(keys):
        if k in p:p[k]=field(cols[i%2],k,p[k],prefix+'_'+k)

def editor(key,default):
    if st.session_state.get('input_mode')=='Advanced JSON':
        return st.text_area('Model configuration (JSON)',json.dumps(default,indent=2),height=410,key=key+'_json')
    p=copy.deepcopy(default)
    if 'negative' not in p or 'positive' not in p:
        section(p,list(p),key);return json.dumps(p)
    st.caption('합성 기본값 · 단위가 표시된 입력 필드. 정확한 실험 물성을 입력하거나 Advanced JSON을 선택하세요.')
    a,b,c,d,e=st.tabs(['① Operating conditions','② Electrolyte','③ Positive electrode','④ Negative electrode','⑤ Separator & solver'])
    with a:section(p,['T_C','current_mAcm2','duration_s','V_min','V_max'],key)
    with b:section(p,['c0_M','kappa_mScm','D_bulk_cm2s','tplus','chi'],key)
    for tab,side in [(c,'positive'),(d,'negative')]:
        with tab:
            ep=p[side];section(ep,['model','thickness_um','porosity','tortuosity','j0_mAcm3','theta'],key+'_'+side)
            with st.expander('Particle, capacity & OCP / advanced kinetics'):
                ep.setdefault('scale_mode','matched');ep.setdefault('lambda_eV',.25);ep.setdefault('w_ads_eV',-.015);ep.setdefault('barrier_eV',.05);ep.setdefault('alpha',.5);ep.setdefault('a_Li',1.);ep.setdefault('scale_Acm3',2.)
                section(ep,['radius_um','Ds_cm2s','capacity_mAhcm3','sigma_Scm','U_ref_V','U_slope_V','scale_mode','lambda_eV','w_ads_eV','barrier_eV','alpha','a_Li','scale_Acm3'],key+'_'+side)
                st.caption('BV/Linear: use matched. ECIT/ICET: reference scale is distinct from volumetric j₀. Non-active fields do not change the model.')
    with e:section(p,['separator_um','separator_porosity','separator_tortuosity','dt_s','nx','nr','ns'],key)
    return json.dumps(p)

def factor_editor(key,f,allowed):
    if st.session_state.get('input_mode')=='Advanced JSON':return st.text_area('Independent factor ranges (JSON)',json.dumps(f,indent=2),height=320,key=key+'_json')
    st.caption('물성 범위를 표에서 편집하세요. Add/delete rows: 2–8 distinct factors. Ranges are independent hypothetical priors.')
    df=st.data_editor(pd.DataFrame(f),num_rows='dynamic',hide_index=True,key=key+'_table',column_config={'name':st.column_config.SelectboxColumn('Factor',options=sorted(allowed),required=True),'low':st.column_config.NumberColumn('Minimum',format='%.6g',required=True),'high':st.column_config.NumberColumn('Maximum',format='%.6g',required=True),'distribution':st.column_config.SelectboxColumn('Distribution',options=['uniform','loguniform'],required=True)})
    return df.to_json(orient='records',double_precision=15)
