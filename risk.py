"""Historical risk and non-overlapping forecast diagnostics; research only."""
import numpy as np
import pandas as pd

def diagnostics(results, minutes=5):
    if results.empty: return {}, pd.DataFrame()
    accepted=results[results.accepted].sort_index(); keep=[]; until=None
    for t in accepted.index:
        if until is None or t>=until:
            keep.append(t); until=t+pd.Timedelta(minutes=3*minutes)
    trades=accepted.loc[keep].copy(); n=len(trades)
    out={'Held-out observations':len(results),'Accepted observations':len(accepted),'Coverage':len(accepted)/len(results),'Non-overlapping observations':n}
    if n:
        hits=int((trades.prediction==trades.label).sum()); p=hits/n; z=1.96
        lo=(p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
        r=trades.net_return; gains=r[r>0].sum(); losses=-r[r<0].sum(); equity=(1+r).cumprod(); peak=np.maximum.accumulate(np.r_[1.,equity.values])[1:]
        out.update({'Directional precision':p,'Wilson lower bound (descriptive)':lo,'Mean net return':r.mean(),'Profit factor':gains/losses if losses>0 else None,'Maximum drawdown':float((equity/peak-1).min())})
    return out,trades

def risk_report(d, market=None):
    daily=d.Close.groupby(d.index.date).last().pct_change().dropna(); out={'Daily observations':len(daily)}
    if len(daily)>=10:
        q=daily.quantile(.05); out.update({'Historical daily VaR 95%':max(0.,-q),'Historical daily expected shortfall':max(0.,-daily[daily<=q].mean()),'Daily volatility':daily.std()})
    if market is not None:
        m=market.Close.groupby(market.index.date).last().pct_change(); a=pd.concat([daily,m],axis=1).dropna()
        if len(a)>=10 and a.iloc[:,1].var()>0: out['Market beta']=a.iloc[:,0].cov(a.iloc[:,1])/a.iloc[:,1].var()
    return out

def scenarios(d, capital=100000):
    return pd.DataFrame({'Price shock':['-10%','-5%','-2%','+2%','+5%','+10%'],'Hypothetical long P/L (INR)':np.array([-.1,-.05,-.02,.02,.05,.1])*capital,'Hypothetical short P/L (INR)':-np.array([-.1,-.05,-.02,.02,.05,.1])*capital})

def bootstrap_paths(d, seed=42):
    r=d.groupby(d.index.date).Close.pct_change().dropna().tail(1000).values
    if len(r)<100: return pd.DataFrame()
    rng=np.random.default_rng(seed); paths=np.cumprod(1+rng.choice(r,(2000,12),replace=True),axis=1)
    return pd.DataFrame(np.quantile(paths,[.05,.5,.95],axis=0).T,columns=['5th percentile','Median','95th percentile'])
