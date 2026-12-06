"""Explicit evidence checks; never infer live entitlement from a successful download."""
import pandas as pd
import numpy as np
from risk import diagnostics

def evidence(results, minutes=5):
    m,t=diagnostics(results,minutes)
    n=len(t)
    days=len(set(t.index.date)) if n else 0
    m['Accepted trading sessions']=days
    m['90% research target demonstrated']=False
    m['Historical screening criteria met']=bool(n>=500 and days>=60 and m.get('Wilson lower bound (descriptive)',0)>.9 and m.get('Mean net return',0)>0)
    m['Forward validation']='Not established: independent prospective records required'
    return m

def feed_report(d,minutes,now=None):
    now=pd.Timestamp.now(tz='Asia/Kolkata') if now is None else pd.Timestamp(now).tz_convert('Asia/Kolkata')
    if d.empty: return {'Connectivity':'No usable bars','Execution suitability':'Unverified'}
    end=d.index[-1]+pd.Timedelta(minutes=minutes)
    return {'Connectivity':'Usable historical bars returned','Bars':len(d),'Last completed bar IST':str(end),'Age minutes':round((now-end).total_seconds()/60,2),'Execution suitability':'Unverified: no licensed real-time feed evidence'}
