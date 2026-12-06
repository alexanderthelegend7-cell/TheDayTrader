import pandas as pd
from live import eligibility

def test_freshness():
    t=pd.Timestamp('2026-12-07 10:00',tz='Asia/Kolkata'); d=pd.DataFrame({'Close':[100]},index=[t])
    assert eligibility(d,5,t+pd.Timedelta(minutes=5))=='Eligible for research only'
    assert eligibility(d,5,t+pd.Timedelta(minutes=10))=='Stale or expired bar'
    assert eligibility(d,5,t-pd.Timedelta(minutes=1))=='Stale or expired bar'
    assert eligibility(d,5,t+pd.Timedelta(days=5))=='Outside regular weekday session'
