import numpy as np
import pandas as pd
TZ='Asia/Kolkata'
def features(raw, minutes=5, now=None):
    d=raw[['Open','High','Low','Close','Volume']].copy().dropna().sort_index()
    if d.index.tz is None: raise ValueError('Timezone missing')
    d.index=d.index.tz_convert(TZ); d=d[~d.index.duplicated()]
    now=pd.Timestamp.now(tz=TZ) if now is None else pd.Timestamp(now).tz_convert(TZ)
    d=d[(d.index+pd.Timedelta(minutes=minutes)<=now)&(d.index.dayofweek<5)].between_time('09:15','15:29')
    d=d[(d.Low>0)&(d.High>=d[['Open','Close','Low']].max(axis=1))&(d.Low<=d[['Open','Close']].min(axis=1))&(d.Volume>=0)]
    c=d.Close; v=d.Volume; day=d.index.date
    d['EMA9']=c.ewm(span=9,adjust=False).mean(); d['EMA21']=c.ewm(span=21,adjust=False).mean()
    delta=c.diff(); gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); d['RSI']=100-100/(1+gain/loss.replace(0,np.nan)); d.loc[(loss==0)&(gain>0),'RSI']=100; d.loc[(loss==0)&(gain==0),'RSI']=50
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean(); d['MACD_hist']=macd-macd.ewm(span=9,adjust=False).mean()
    d['VWAP']=(((d.High+d.Low+c)/3*v).groupby(day).cumsum()/v.groupby(day).cumsum().replace(0,np.nan))
    tr=pd.concat([d.High-d.Low,(d.High-c.shift()).abs(),(d.Low-c.shift()).abs()],axis=1).max(axis=1); d['ATR']=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    d['RVOL']=v/v.groupby(day).transform(lambda x:x.shift().rolling(12,min_periods=6).mean()).replace(0,np.nan)
    d['Resistance']=d.High.groupby(day).transform(lambda x:x.shift().rolling(12,min_periods=6).max()); d['Support']=d.Low.groupby(day).transform(lambda x:x.shift().rolling(12,min_periods=6).min())
    d['Score']=0
    rules=[(d.EMA9>d.EMA21,d.EMA9<d.EMA21,20),(c>d.VWAP,c<d.VWAP,20),(d.RSI.between(55,75),d.RSI.between(25,45),15),(d.MACD_hist>0,d.MACD_hist<0,15),(c>d.Resistance,c<d.Support,20),((d.RVOL>=1.5)&(c>d.Open),(d.RVOL>=1.5)&(c<d.Open),10)]
    for up,down,w in rules: d['Score']+=np.where(up,w,np.where(down,-w,0))
    valid=d[['RSI','ATR','RVOL','Support','Resistance','VWAP']].notna().all(axis=1)&(d.ATR>0)&(v>0)
    d['Signal']=np.select([valid&(d.Score>=80),valid&(d.Score<=-80),valid&(d.Score>=60),valid&(d.Score<=-60)],['STRONG BUY','STRONG SELL','BUY','SELL'],default='NO TRADE')
    return d

def snapshot(d,minutes=5,now=None):
    if len(d)<30: return {'Signal':'NO TRADE','Status':'Insufficient bars'}
    now=pd.Timestamp.now(tz=TZ) if now is None else pd.Timestamp(now).tz_convert(TZ)
    r=d.iloc[-1]; end=d.index[-1]+pd.Timedelta(minutes=minutes); age=(now-end).total_seconds()/60
    status='Unverified feed — research only'
    if now.weekday()>=5 or not (pd.Timestamp('09:15').time()<=now.time()<pd.Timestamp('15:15').time()): status='Outside scan window'
    elif end.date()!=now.date() or age>10 or age<0: status='Stale or invalid timestamp'
    return {'Price':round(r.Close,2),'Score':int(r.Score),'Signal':'NO TRADE','Research setup':r.Signal,'Status':status,'Bar end IST':str(end),'Age min':round(age,1)}

def backtest(d, cost_bps=20):
    # Signal at close, entry next open; conservative stop-first if both touched; exit same session.
    trades=[]; i=0
    while i<len(d)-1:
        r=d.iloc[i]; nxt=d.iloc[i+1]; t=d.index[i]; nt=d.index[i+1]
        if r.Signal not in ('STRONG BUY','STRONG SELL') or t.date()!=nt.date() or nt.hour>=15 or not np.isfinite(r.ATR): i+=1; continue
        side=1 if r.Signal=='STRONG BUY' else -1; entry=float(nxt.Open); risk=float(r.ATR)*1.5; stop=entry-side*risk; target=entry+side*2*risk; j=i+1
        while j<len(d) and d.index[j].date()==nt.date():
            b=d.iloc[j]; stophit=b.Low<=stop if side==1 else b.High>=stop; targethit=b.High>=target if side==1 else b.Low<=target
            if stophit: exitp=min(stop,b.Open) if side==1 else max(stop,b.Open); reason='stop'; break
            if targethit: exitp=target; reason='target'; break
            if j+1==len(d) or d.index[j+1].date()!=nt.date(): exitp=b.Close; reason='last available bar'; break
            j+=1
        trades.append({'Entry time':str(nt),'Exit time':str(d.index[j]),'Side':'Long' if side==1 else 'Short','Entry':entry,'Exit':exitp,'Net return %':100*side*(exitp-entry)/entry-cost_bps/100,'Reason':reason}); i=j+1
    return pd.DataFrame(trades)
