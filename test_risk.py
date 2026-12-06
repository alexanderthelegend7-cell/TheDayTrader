import pandas as pd
from risk import diagnostics, scenarios

def test_nonoverlap():
    idx=pd.date_range('2025-01-01 09:15',periods=7,freq='5min',tz='Asia/Kolkata')
    d=pd.DataFrame({'accepted':True,'prediction':1,'label':1,'net_return':.01},index=idx)
    m,t=diagnostics(d,5)
    assert len(t)==3 and m['Directional precision']==1 and m['Wilson lower bound (descriptive)']<1
    assert m['Maximum drawdown']==0

def test_shocks():
    assert scenarios(None,10000).iloc[0,1]==-1000
