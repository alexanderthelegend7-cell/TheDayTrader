import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLS=['ret1','ret3','trend','vwap','rsi','macd','atr','rvol','range','score','market']
def dataset(d, market=None, minutes=5, cost=20):
    x=pd.DataFrame(index=d.index); c=d.Close; g=d.groupby(d.index.date)
    x['ret1']=g.Close.pct_change(); x['ret3']=g.Close.pct_change(3)
    x['trend']=(d.EMA9-d.EMA21)/c; x['vwap']=(c-d.VWAP)/c; x['rsi']=d.RSI/100; x['macd']=d.MACD_hist/c; x['atr']=d.ATR/c; x['rvol']=d.RVOL; x['range']=(d.High-d.Low)/c; x['score']=d.Score/100
    x['market']=np.nan if market is None else market.reindex(x.index)
    # Predict direction of next 3 complete bars, entry next open; no cross-session labels.
    entry=g.Open.shift(-1); exitp=g.Close.shift(-3); future=pd.Series(d.index,index=d.index).groupby(d.index.date).shift(-3)
    r=exitp/entry-1; valid=(future-pd.Series(d.index,index=d.index))==pd.Timedelta(minutes=3*minutes)
    x['return']=r.where(valid); x['label']=np.where(r>cost/10000,1,np.where(r< -cost/10000,-1,0)); x.loc[~valid,'label']=np.nan
    return x.replace([np.inf,-np.inf],np.nan)

def models():
    return [make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42)), RandomForestClassifier(n_estimators=80,max_depth=5,min_samples_leaf=15,n_jobs=1,random_state=42),HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=9,min_samples_leaf=20,random_state=42)]
def fit_predict(train,test):
    probs=[]
    for m in models():
        m.fit(train[COLS],train.label.astype(int)); p=m.predict_proba(test[COLS]); probs.append(np.column_stack([p[:,list(m.classes_).index(k)] if k in m.classes_ else np.zeros(len(test)) for k in [-1,0,1]]))
    a=np.stack(probs); mean=a.mean(axis=0); cls=mean.argmax(axis=1); agreement=(a.argmax(axis=2)==cls).all(axis=0)
    return np.array([-1,0,1])[cls],mean.max(axis=1),agreement

def evaluate(x, threshold=.9, cost=20):
    clean=x.dropna(subset=COLS+['label','return']); days=np.array(sorted(set(clean.index.date))); results=[]
    if len(days)<12: return pd.DataFrame(),None
    # expanding training by whole sessions; disjoint test sessions, no tuning on tests
    start=max(8,len(days)//2)
    for i in range(start,len(days),3):
        train=clean[np.isin(clean.index.date,days[:i])]; test=clean[np.isin(clean.index.date,days[i:i+3])]
        if len(train)<150 or train.label.nunique()<2 or test.empty: continue
        pred,score,agree=fit_predict(train,test); out=test[['label','return']].copy(); out['prediction']=pred; out['model_score']=score; out['accepted']=agree&(score>=threshold)&(pred!=0); out['net_return']=pred*out['return']-cost/10000; results.append(out)
    latest=x.dropna(subset=COLS).tail(1); forecast=None
    # require latest feature row, not a silently older row
    if len(clean)>=150 and clean.label.nunique()>=2 and not latest.empty and latest.index[-1]==x.index[-1]:
        p,s,a=fit_predict(clean,latest); forecast=(int(p[0]),float(s[0]),bool(a[0]))
    return (pd.concat(results) if results else pd.DataFrame()),forecast
