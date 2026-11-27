"""Default render-path smoke check; not a Streamlit runtime/browser test."""
import sys,types,copy
class State(dict):
    def __getattr__(self,k):return self[k]
    def __setattr__(self,k,v):self[k]=v
class Mock(types.ModuleType):
    def __init__(self):super().__init__('streamlit');self.session_state=State();self.step='① Material library'
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def columns(self,n):return [self]*(n if isinstance(n,int) else len(n))
    def radio(self,label,options,**kw):return self.step if label=='Project workflow / 진행 단계' else options[0]
    def selectbox(self,label,options,index=0,**kw):
        if label=='Run B (optional)' and len(options)>2:return options[2]
        return list(options)[index]
    def button(self,*a,**kw):return False
    def form_submit_button(self,*a,**kw):return False
    def text_input(self,*a,value='',**kw):return value
    def text_area(self,*a,value='',**kw):return value
    def number_input(self,*a,value=0,**kw):return value
    def checkbox(self,*a,value=False,**kw):return value
    def file_uploader(self,*a,**kw):return None
    def form(self,*a,**kw):return self
    def expander(self,*a,**kw):return self
    def spinner(self,*a,**kw):return self
    def tabs(self,names):return [self]*len(names)
    def __getattr__(self,k):return lambda *a,**kw:None
st=Mock();sys.modules['streamlit']=st
import workspace_ui as ui,workspace as w,fullcell
p=ui.project();[w.run(p,s) for s in p['scenarios']]
for step in ['① Material library','② Build & simulate','③ Compare & report','④ Save / restore']:
    st.step=step;ui.render();print(step,'PASS')
# Test staging per analysis module (no browser widget checks)
for page in ['Full-cell simulation · v0.10','Dimensionless design · v0.14','Global sensitivity · v0.15','Calibration & holdout · v0.11']:
    ui.send_to(page,p['scenarios'][1]);c,k=ui.module_config(page,'key',fullcell.defaults());assert c['kappa_mScm']==6 and k!='key';c['kappa_mScm']=7;assert p['scenarios'][1]['config']['kappa_mScm']==6;print(page,'staging PASS')
ui.clear_staged();assert not any(k.startswith('workspace_input_') for k in st.session_state);print('Clear staged data PASS')
print('Mock only; not a real browser or widget-state test.')
