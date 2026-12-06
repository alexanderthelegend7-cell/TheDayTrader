import pandas as pd
import numpy as np
from engine import features,snapshot,backtest
idx=pd.date_range('2026-12-04 09:15',periods=70,freq='5min',tz='Asia/Kolkata'); c=np.linspace(100,120,len(idx)); d=pd.DataFrame({'Open':c-.1,'High':c+.2,'Low':c-.3,'Close':c,'Volume':1000+np.arange(len(c))},index=idx); f=features(d,5,pd.Timestamp('2026-12-04 15:15',tz='Asia/Kolkata')); assert len(f)==70; assert f.Score.between(-100,100).all(); assert snapshot(f,5,pd.Timestamp('2026-12-06 10:00',tz='Asia/Kolkata'))['Signal']=='NO TRADE'; assert snapshot(f,5,pd.Timestamp('2026-12-04 15:10',tz='Asia/Kolkata'))['Signal']=='NO TRADE'; backtest(f); print('Synthetic engine checks passed')
