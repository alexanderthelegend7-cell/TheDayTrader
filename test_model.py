import unittest
import numpy as np
import pandas as pd
from engine import features
from model import dataset,evaluate
class TestModel(unittest.TestCase):
    def test_walkforward(self):
        rng=np.random.default_rng(42); idx=pd.DatetimeIndex([t for day in pd.bdate_range('2025-01-01',periods=20) for t in pd.date_range(day+pd.Timedelta(hours=9,minutes=15),periods=75,freq='5min',tz='Asia/Kolkata')]); c=100*np.exp(np.cumsum(rng.normal(0,.004,len(idx)))); raw=pd.DataFrame({'Open':c,'High':c*1.002,'Low':c*.998,'Close':c,'Volume':rng.integers(100,1000,len(idx))},index=idx); d=features(raw); x=dataset(d,d.Close.pct_change()); self.assertTrue(x.groupby(x.index.date).tail(3).label.isna().all()); r,p=evaluate(x,.9); self.assertFalse(r.empty); self.assertIsNotNone(p); self.assertTrue((r.loc[r.accepted,'model_score']>=.9).all()); self.assertTrue(r.index.is_unique)
if __name__=='__main__': unittest.main()
