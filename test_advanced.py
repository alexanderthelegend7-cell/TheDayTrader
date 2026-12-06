import numpy as np
import pandas as pd
from advanced import advanced_dataset,fit
from model import COLS
from journal import connect,record,settle,report
from engine import features

def test_calibration():
    rng=np.random.default_rng(1)
    def data(n):
        d=pd.DataFrame(rng.normal(size=(n,len(COLS))),columns=COLS); d['label']=np.tile([-1,0,1],n//3+1)[:n]; d['regime']='range'; return d
    p=fit(data(180),data(150),data(12),False)
    assert np.allclose(p[3].sum(axis=1),1) and len(p[0])==12

def test_journal(tmp_path):
    db=connect(str(tmp_path/'test.db')); t=pd.Timestamp('2025-01-02 10:00',tz='Asia/Kolkata'); delta=pd.Timedelta(minutes=5)
    assert record(db,'X',t,5,1,.95,20,'test',t+delta)
    assert not record(db,'X',t,5,1,.95,20,'test',t+delta)
    assert not record(db,'Y',t,5,1,.95,20,'test',t+2*delta)
    d=pd.DataFrame({'Open':[100]*4,'Close':[101]*4},index=[t+j*delta for j in range(1,5)])
    assert settle(db,'X',d,5,'test',t+4*delta)==0
    assert settle(db,'X',d,5,'test',t+5*delta)==1
    assert report(db).hit.iloc[0]==1
