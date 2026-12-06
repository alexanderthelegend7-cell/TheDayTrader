"""Chronological calibration; optional boosted ensemble, regime-conditioned calibration."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from model import COLS, models, dataset
CLASSES=np.array([-1,0,1])
VERSION='v6-calibrated-h4'

def advanced_dataset(d, market, minutes, cost):
    x=dataset(d,market,minutes,cost)
    # One full bar of execution latency: entry at bar t+2, exit at t+4 close.
    g=d.groupby(d.index.date); stamps=pd.Series(d.index,index=d.index)
    ok=np.ones(len(d),dtype=bool)
    for j in range(1,5): ok &= ((stamps.groupby(d.index.date).shift(-j)-stamps)==pd.Timedelta(minutes=j*minutes)).to_numpy()
    r=(g.Close.shift(-4)/g.Open.shift(-2)-1).where(ok)
    x['return']=r; x['label']=np.where(r>cost/10000,1,np.where(r< -cost/10000,-1,0)); x.loc[r.isna(),'label']=np.nan
    x['regime']=np.select([x.trend>.002,x.trend<-.002],['up','down'],default='range')
    return x

def learners(boost):
    ms=models()
    if boost:
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        from catboost import CatBoostClassifier
        ms += [XGBClassifier(n_estimators=60,max_depth=3,n_jobs=1,random_state=42,verbosity=0),LGBMClassifier(n_estimators=60,max_depth=3,n_jobs=1,random_state=42,verbosity=-1),CatBoostClassifier(iterations=60,depth=4,thread_count=1,random_seed=42,verbose=False,allow_writing_files=False)]
    return ms

def fit(train,cal,test,boost=False):
    if train.label.nunique()!=3 or cal.label.nunique()!=3: return None
    a=[]; b=[]
    for m in learners(boost):
        m.fit(train[COLS].to_numpy(),train.label.to_numpy(dtype=int)+1)
        a.append(m.predict_proba(cal[COLS].to_numpy())); b.append(m.predict_proba(test[COLS].to_numpy()))
    ca=np.mean(a,axis=0); te=np.mean(b,axis=0)
    def calibrate(p,y,q):
        lr=LogisticRegression(max_iter=500,C=1).fit(np.log(np.clip(p,1e-6,1)),y)
        return lr.predict_proba(np.log(np.clip(q,1e-6,1)))
    probs=calibrate(ca,cal.label.astype(int),te)
    for regime in ['up','down','range']:
        ix=(cal.regime==regime).to_numpy(); jx=(test.regime==regime).to_numpy()
        if ix.sum()>=120 and cal.loc[ix,'label'].value_counts().reindex(CLASSES,fill_value=0).min()>=20 and jx.any():
            probs[jx]=calibrate(ca[ix],cal.loc[ix,'label'].astype(int),te[jx])
    k=probs.argmax(axis=1); agree=(np.stack(b).argmax(axis=2)==k).all(axis=0)
    return CLASSES[k],probs.max(axis=1),agree,probs

def evaluate_advanced(x,threshold=.9,cost=20,boost=False):
    clean=x.dropna(subset=COLS+['label','return']); days=sorted(set(clean.index.date)); results=[]; forecast=None
    def split(ds):
        cut=max(5,int(len(ds)*.7)); return (clean[np.isin(clean.index.date,ds[:cut])],clean[np.isin(clean.index.date,ds[cut:])])
    for i in range(max(10,len(days)//2),len(days),4):
        tr,ca=split(days[:i]); te=clean[np.isin(clean.index.date,days[i:i+4])]
        if len(tr)<150 or len(ca)<75 or te.empty: continue
        p=fit(tr,ca,te,boost)
        if p is None: continue
        pred,score,agree,pr=p; o=te[['label','return','regime']].copy(); o['prediction']=pred; o['model_score']=score; o['accepted']=agree&(score>=threshold)&(pred!=0); o['net_return']=pred*o['return']-cost/10000
        o[['p_down','p_flat','p_up']]=pr; results.append(o)
    latest=x.tail(1).dropna(subset=COLS)
    if len(days)>=10 and not latest.empty:
        tr,ca=split(days)
        if len(tr)>=150 and len(ca)>=75:
            p=fit(tr,ca,latest,boost)
            if p is not None: forecast=(int(p[0][0]),float(p[1][0]),bool(p[2][0]))
    return pd.concat(results) if results else pd.DataFrame(),forecast
