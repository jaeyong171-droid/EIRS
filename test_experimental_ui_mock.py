"""Exercise the UI render and import/transfer branches with a fake Streamlit API.
Not a real Streamlit runtime or widget lifecycle test.
"""
import sys,types
class Mock(types.ModuleType):
    def __init__(self):super().__init__('streamlit');self.session_state={};self.kind='EIS';self.method='conductivity';self.normalize=True;self.save=False
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def columns(self,n):return [self]*(n if isinstance(n,int) else len(n))
    def tabs(self,names):return [self]*len(names)
    def radio(self,label,options,**kw):
        if label=='Data type / 분석 종류':return self.kind
        if label=='Data source':return 'Synthetic example'
        return list(options)[0]
    def selectbox(self,label,options,index=0,**kw):
        if label=='Property to derive / 추출 물성':return self.method
        return list(options)[index]
    def number_input(self,label,*args,value=0,**kw):return value
    def checkbox(self,label,value=False,**kw):return True if label.startswith('I checked') or label.startswith('I verified') else value
    def button(self,label,*a,**kw):return self.normalize and label.startswith('Normalize')
    def form_submit_button(self,label,*a,**kw):return self.save and label.startswith('Register derived')
    def text_input(self,label,value='',**kw):return value
    def text_area(self,label,value='',**kw):return 'Synthetic test fixture'
    def expander(self,*a,**kw):return self
    def form(self,*a,**kw):return self
    def error(self,x):raise AssertionError(x)
    def __getattr__(self,k):return lambda *a,**kw:None
st=Mock();sys.modules['streamlit']=st
import experimental_ui as u
u.importer();u.snapshot();assert st.session_state['exp_import']['meta']['kind']=='EIS';print('EIS synthetic import and snapshot PASS')
st.kind='Time series';u.importer();u.snapshot();assert st.session_state['exp_import']['meta']['kind']=='Time series';print('CA synthetic import and snapshot PASS')
st.save=True;u.transfer();assert len(st.session_state['research_project']['profiles'])==5;print('Conductivity transfer PASS')
st.save=False;st.method='blocking';u.transfer();st.method='exchange';u.transfer();st.method='geometry';u.transfer();print('Other conversion default render branches PASS')
