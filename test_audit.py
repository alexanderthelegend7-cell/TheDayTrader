import pandas as pd
from audit import evidence,feed_report

def test_no_false_claim():
    r=pd.DataFrame({'accepted':[True]*10,'prediction':[1]*10,'label':[1]*10,'net_return':[.01]*10},index=pd.date_range('2025-01-01 09:15',periods=10,freq='15min',tz='Asia/Kolkata'))
    a=evidence(r); assert a['Directional precision']==1; assert not a['Historical screening criteria met']; assert not a['90% research target demonstrated']

def test_feed():
    d=pd.DataFrame({'Close':[100]},index=pd.date_range('2025-01-01 09:15',periods=1,tz='Asia/Kolkata'))
    a=feed_report(d,5,pd.Timestamp('2025-01-01 09:25',tz='Asia/Kolkata')); assert a['Age minutes']==5; assert 'Unverified' in a['Execution suitability']
