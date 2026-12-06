import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import requests
import xml.etree.ElementTree as ET
from engine import features,snapshot,backtest
from model import dataset,evaluate
from risk import diagnostics,risk_report,scenarios,bootstrap_paths
from audit import evidence,feed_report
from urllib.parse import quote
st.set_page_config(page_title='TradeTrace AI Pro V7 — Live Intelligence',page_icon='📈',layout='wide')
st.title('TradeTrace AI Pro V7 — Live Intelligence'); st.caption('Independent NSE research • No broker connection • No order execution')
with st.expander('Data and model status — research only'):
    st.write('Yahoo Finance is unofficial, potentially delayed and not verified for execution. Model scores are uncalibrated votes, not probabilities of profit. 90% is an experimental target, not a demonstrated result. News and global context are not model inputs except Nifty returns. Use only where data terms permit.')
st.caption('Research only · No live execution recommendations · Accuracy measured on held-out sessions')
DEFAULT='RELIANCE,TCS,INFY,HDFCBANK,ICICIBANK,SBIN,AXISBANK,LT,ITC,BHARTIARTL,MARUTI,TATASTEEL,SUNPHARMA,NTPC,POWERGRID,ONGC,HINDUNILVR,BAJFINANCE,KOTAKBANK'
@st.cache_data(ttl=120,show_spinner=False)
def fetch(symbols,minutes):
    return yf.download(list(symbols),interval=f'{minutes}m',period='1mo',group_by='ticker',auto_adjust=False,threads=4,progress=False,timeout=12)
def extract(raw,s):
    if isinstance(raw.columns,pd.MultiIndex):
        if s in raw.columns.get_level_values(0): return raw[s]
        return raw.xs(s,axis=1,level=1)
    return raw
with st.expander('Deployment diagnostics'):
    import sys
    st.write({'Python':sys.version.split()[0],'Streamlit':st.__version__,'Yahoo client':yf.__version__,'Runtime':'Dashboard rendered'})
    probe_permission=st.checkbox('I confirm provider terms permit this connectivity probe')
    if st.button('Verify external data connectivity') and probe_permission:
        try:
            probe=yf.download('RELIANCE.NS',period='5d',interval='5m',auto_adjust=False,progress=False,timeout=12)
            st.json(feed_report(features(extract(probe,'RELIANCE.NS'),5),5))
        except Exception as ex: st.error(f'Data probe failed: {ex}')
@st.cache_data(ttl=900)
def headlines(q):
    r=requests.get('https://news.google.com/rss/search?q='+quote(q+' when:2d')+'&hl=en-IN&gl=IN&ceid=IN:en',timeout=12); r.raise_for_status()
    return pd.DataFrame([{'Headline':i.findtext('title'),'Published':i.findtext('pubDate'),'Link':i.findtext('link')} for i in ET.fromstring(r.content).findall('./channel/item')[:15]])
with st.sidebar:
    syms=st.text_area('NSE symbols',DEFAULT); minutes=st.selectbox('Interval (minutes)',[5,15]); cost=st.number_input('Estimated round-trip cost (bps)',0,200,20); threshold=st.slider('Research model vote threshold',.50,.99,.90,.01); run=st.button('Scan market',type='primary'); st.caption('Manual detailed analysis remains available below the automatic scanner.')
    allowed=st.checkbox('I confirm price data access and research use are permitted by provider terms')
from live import eligibility, forecast
from journal import connect, record, settle, report
from contextlib import closing
st.subheader('Automatic intraday research scanner')
st.caption('Refreshes while this browser session is active. No exchange-grade live data guarantee; no execution recommendations.')
auto=st.checkbox('Enable automatic scanning',value=True)
boost_live=st.checkbox('Use all six models (higher CPU usage)',value=True)
limit=st.selectbox('Maximum model candidates per cycle',[2,3,5],index=0)
@st.cache_data(ttl=120,show_spinner=False)
def auto_fetch(symbols, interval):
    return fetch(symbols,interval)
@st.cache_data(ttl=300,show_spinner=False,max_entries=100)
def auto_forecast(d,market,interval,cost,boost):
    return forecast(d,market,interval,cost,boost)
@st.fragment(run_every=60 if auto and allowed else None)
def live_panel():
    if not auto or not allowed:
        st.info('Enable scanning and confirm provider permissions in the sidebar.'); return
    now=pd.Timestamp.now(tz='Asia/Kolkata')
    st.caption('Last cycle started: '+str(now.floor('s')))
    if now.weekday()>=5 or not ('09:15'<=now.strftime('%H:%M')<'15:30'):
        st.info('Outside regular weekday market hours. No new predictions.'); return
    symbols=tuple(dict.fromkeys(t.strip().upper().removesuffix('.NS')+'.NS' for t in syms.split(',') if t.strip()))[:50]
    if not symbols: return
    try: raw=auto_fetch(symbols+('^NSEI',),minutes)
    except Exception as ex: st.error('Feed unavailable: '+str(ex)[:160]); return
    frames={}; rows=[]; candidates=[]
    for ticker in symbols+('^NSEI',):
        try:
            d=features(extract(raw,ticker),minutes); frames[ticker]=d
            if ticker=='^NSEI': continue
            status=eligibility(d,minutes,pd.Timestamp.now(tz='Asia/Kolkata'))
            row={'Stock':ticker,'Status':status,'Research classification':'Abstain','Model score':None}
            if not d.empty:
                row.update({'Bar start IST':str(d.index[-1]),'Technical score':int(d.Score.iloc[-1])})
                if status=='Eligible for research only' and abs(d.Score.iloc[-1])>=60: candidates.append((abs(d.Score.iloc[-1]),ticker,row))
            rows.append(row)
        except Exception as ex: rows.append({'Stock':ticker,'Status':'Unavailable: '+str(ex)[:100]})
    market=frames.get('^NSEI')
    benchmark_ok=market is not None and eligibility(market,minutes,pd.Timestamp.now(tz='Asia/Kolkata'))=='Eligible for research only'
    source='Yahoo research'
    try:
        with closing(connect()) as db:
            for ticker,d in frames.items():
                if ticker!='^NSEI': settle(db,ticker,d,minutes,source)
            if benchmark_ok:
                m=market.groupby(market.index.date).Close.pct_change()
                for _,ticker,row in sorted(candidates,key=lambda item:item[0],reverse=True)[:limit]:
                    try:
                        d=frames[ticker]
                        if d.index[-1]!=market.index[-1]: row['Status']='Benchmark timestamp mismatch'; continue
                        result=auto_forecast(d,m,minutes,cost,boost_live)
                        if result is None: row['Status']='Insufficient training or calibration data'; continue
                        side,score,agree=result; row['Model score']=round(score,4)
                        if side and agree and score>=threshold:
                            status=eligibility(d,minutes,pd.Timestamp.now(tz='Asia/Kolkata'))
                            if status!='Eligible for research only': row['Status']=status; continue
                            saved=record(db,ticker,d.index[-1],minutes,side,score,cost,source,variant='v7-auto-boost' if boost_live else 'v7-auto-base')
                            row['Research classification']='Bullish' if side==1 else 'Bearish'
                            row['Status']='Recorded' if saved else 'Not newly recorded (duplicate or expired)'
                    except Exception as ex: row['Status']='Model error: '+str(ex)[:120]
            log=report(db); auto_log=log[log.version.str.contains('v7-auto',na=False)]
        st.dataframe(pd.DataFrame(rows),hide_index=True)
        if not benchmark_ok: st.warning('Benchmark missing or stale; no model predictions.')
        st.caption(f'{len(candidates)} technical candidates; at most {limit} receive model evaluation per cycle. Others abstain. Cached feed may refresh only every two minutes.')
        done=auto_log.dropna(subset=['hit']); st.write({'recorded':len(auto_log),'resolved':len(done),'net_positive_fraction':float(done.hit.mean()) if len(done) else None})
        st.caption('Local journal may reset on free hosting; overlapping predictions are not independent. Scores do not establish accuracy.')
        st.download_button('Export automatic journal',auto_log.to_csv(index=False),'auto_journal.csv',key='auto_export')
    except Exception as ex: st.error('Journal or scanner error: '+str(ex)[:160])
live_panel()
if run and not allowed: st.warning('Confirm data permissions before fetching.')
if run and allowed:
    symbols=tuple(dict.fromkeys(s.strip().upper().removesuffix('.NS')+'.NS' for s in syms.split(',') if s.strip()))[:50]
    if not symbols: st.stop()
    try:
        with st.spinner('Downloading available prices…'):
            raw=fetch(symbols+('^NSEI',),minutes); frames={}; errors=[]
            for s in symbols+('^NSEI',):
                try:
                    d=features(extract(raw,s),minutes)
                    if d.empty: raise ValueError('No complete bars')
                    frames[s]=d
                except Exception as e: errors.append({'Stock':s,'Status':str(e)[:150]})
            st.session_state['scan']=(frames,errors,minutes)
    except Exception as e: st.error(str(e))
if not allowed: st.session_state.pop('scan',None); st.stop()
if 'scan' not in st.session_state: st.info('Select Scan market for optional detailed analysis.'); st.stop()
frames,errors,interval=st.session_state['scan']; stocks=[s for s in frames if s!='^NSEI']; rows=[{'Stock':s,**snapshot(frames[s],interval)} for s in stocks]+errors
if rows:
    table=pd.DataFrame(rows)
    if 'Score' in table: table=table.sort_values('Score',key=lambda a:a.abs(),ascending=False)
    st.subheader('Technical research scanner'); st.dataframe(table,hide_index=True); st.download_button('Export scanner',table.to_csv(index=False),'scanner.csv')
if not stocks: st.stop()
s=st.selectbox('Stock for detailed analysis',stocks); d=frames[s]; market=frames.get('^NSEI'); m=None if market is None else market.groupby(market.index.date).Close.pct_change()
a,b,c,e,f=st.tabs(['Chart and indicators','Ensemble model and validation','News context','Risk lab','Global context'])
with a:
    z=d.tail(120); fig=go.Figure(go.Candlestick(x=z.index,open=z.Open,high=z.High,low=z.Low,close=z.Close));
    for k in ['EMA9','EMA21','VWAP']: fig.add_scatter(x=z.index,y=z[k],name=k)
    fig.update_layout(xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
with b:
    st.write('Three-model ensemble: logistic regression, random forest, histogram gradient boosting. Target: next three bars direction after estimated costs. Whole-session expanding walk-forward evaluation. Scores are not calibrated probabilities.')
    if st.button('Train and evaluate selected stock'):
        with st.spinner('Running chronological validation…'):
            x=dataset(d,m,interval,cost); results,pred=evaluate(x,threshold,cost)
            st.session_state['evaluation']=(s,interval,d.index[-1],cost,threshold,results,pred)
    ev=st.session_state.get('evaluation')
    if ev and ev[:5]==(s,interval,d.index[-1],cost,threshold):
        results,pred=ev[5:]; accepted=results[results.accepted] if not results.empty else results
        st.metric('Held-out observations',len(results)); st.metric('Accepted observations',len(accepted))
        if len(results): st.metric('Coverage',f'{len(accepted)/len(results):.1%}')
        if len(accepted):
            st.metric('Directional precision',f'{(accepted.prediction==accepted.label).mean():.1%}'); st.metric('Mean hypothetical net return',f'{accepted.net_return.mean():.3%}'); st.caption('Overlapping forecast windows; not independent trades or portfolio returns. No accuracy claim, even if observed precision exceeds 90%.'); st.dataframe(accepted); st.download_button('Export held-out predictions',results.to_csv(),'validation.csv')
        else: st.info('No accepted held-out observations or insufficient history.')
        if not results.empty:
            metrics, independent=diagnostics(results,interval)
            metrics.update(evidence(results,interval))
            st.subheader('Non-overlapping validation diagnostics')
            st.json(metrics)
            st.caption('Wilson bound is descriptive; serial dependence may invalidate nominal coverage. No prospective validation yet.')
            if not independent.empty: st.dataframe(independent)
        if pred:
            p,score,agree=pred; st.write(f'Latest historical model vote: {score:.1%}; unanimous: {agree}; bar: {d.index[-1]}'); st.write('Research classification: '+({1:'Bullish',-1:'Bearish',0:'Neutral'}[p] if agree and score>=threshold else 'Abstain'))
        st.caption('No actionable calls: feed and predictive performance are not independently verified.')
with c:
    if st.button('Load headlines'):
        try: st.dataframe(headlines(s.removesuffix('.NS')+' NSE stock India'),column_config={'Link':st.column_config.LinkColumn('Source')})
        except Exception as e: st.error(str(e))
    st.caption('News is context only, not scored or used for model training.')

with e:
    st.subheader('Historical risk and stress laboratory')
    st.json(risk_report(d,market))
    st.caption('Short sample; empirical daily risk estimates are unstable and not guaranteed loss bounds.')
    capital=st.number_input('Hypothetical exposure (INR)',min_value=1000,value=100000,step=1000)
    st.dataframe(scenarios(d,capital),hide_index=True)
    paths=bootstrap_paths(d)
    if not paths.empty: st.line_chart(paths)
    st.caption('IID historical-return bootstrap, 12 bars; ignores dependence, regime changes and execution constraints. Not a forecast.')
with f:
    st.caption('Global context only; not used by prediction models. Daily prices may be delayed.')
    if st.button('Load global context'):
        try:
            tickers=['^GSPC','^IXIC','^N225','CL=F','GC=F','INR=X','^INDIAVIX']
            rawglobal=yf.download(tickers,period='1mo',interval='1d',group_by='ticker',progress=False,threads=2,timeout=12)
            items=[]
            for ticker in tickers:
                try:
                    z=extract(rawglobal,ticker).Close.dropna(); items.append({'Instrument':ticker,'Last price':float(z.iloc[-1]),'Daily change %':float(z.pct_change().iloc[-1]*100),'Date':str(z.index[-1])})
                except Exception: items.append({'Instrument':ticker,'Status':'Unavailable'})
            st.dataframe(pd.DataFrame(items),hide_index=True)
        except Exception as ex: st.error(str(ex))

st.divider()
st.header('Advanced research and prospective validation')
from advanced import advanced_dataset,evaluate_advanced
from intelligence import sentiment,explain,csv_bars
from journal import connect,record,settle,report
import os
with st.expander('Advanced model / permitted data',expanded=False):
    st.caption('Separate research model: entry at second next bar open, exit at fourth next bar close. Calibration is fitted only on earlier held-out sessions; regime calibration uses minimum class counts.')
    upload=st.file_uploader('Optional authorized OHLCV CSV for selected symbol',type='csv')
    source='Yahoo research'; ad=d; am=m
    if upload is not None:
        provider=st.text_input('CSV provider / dataset identifier')
        permit=st.checkbox('I have permission to use and retain this dataset for research')
        if not permit or not provider.strip(): st.stop()
        try: ad=features(csv_bars(upload),interval); source='CSV: '+provider.strip(); am=None
        except Exception as ex: st.error(str(ex)); st.stop()
        # No fabricated benchmark: use separately supplied, permitted market series.
        benchmark=st.file_uploader('Authorized matching Nifty OHLCV CSV (required for CSV model)',type='csv')
        if benchmark is not None:
            try:
                bm=features(csv_bars(benchmark),interval); am=bm.groupby(bm.index.date).Close.pct_change()
            except Exception as ex: st.error(str(ex)); st.stop()
    boost=st.checkbox('Include XGBoost, LightGBM and CatBoost (slower)',value=True)
    import hashlib
    digest=hashlib.sha256(pd.util.hash_pandas_object(ad,index=True).values.tobytes()+(pd.util.hash_pandas_object(am,index=True).values.tobytes() if am is not None else b'')).hexdigest()
    key6=(s,interval,cost,threshold,source,boost,digest)
    if st.button('Run calibrated chronological evaluation'):
        try:
            with st.spinner('Training and calibrating separate chronological folds…'):
                rr,ff=evaluate_advanced(advanced_dataset(ad,am,interval,cost),threshold,cost,boost)
            st.session_state['v6']=(key6,rr,ff)
        except Exception as ex: st.error('Advanced model failed: '+str(ex)[:300])
    ev6=st.session_state.get('v6'); evidence6={}
    if ev6 and ev6[0]==key6:
        rr,ff=ev6[1:]; aa=rr[rr.accepted] if len(rr) else rr
        st.write({'held_out':len(rr),'accepted':len(aa),'precision':float((aa.prediction==aa.label).mean()) if len(aa) else None,'coverage':len(aa)/len(rr) if len(rr) else None})
        if len(rr):
            import numpy as np
            pmat=rr[['p_down','p_flat','p_up']].to_numpy(); truth=np.eye(3)[rr.label.astype(int).to_numpy()+1]
            st.metric('Multiclass Brier score',float(np.mean(np.sum((pmat-truth)**2,axis=1))))
            st.dataframe(rr.groupby('regime').agg(observations=('label','size'),accepted=('accepted','sum'))); st.download_button('Export advanced held-out predictions',rr.to_csv(),'v6_validation.csv')
        if ff:
            side,prob,agree=ff; evidence6={'direction':side,'calibrated_score':prob,'agreement':agree,'bar':str(ad.index[-1]),'source':source,'historical_accepted':len(aa)}; st.json(evidence6)
            if agree and prob>=threshold and side!=0 and st.button('Record prospective research prediction'):
                with connect() as db: saved=record(db,s,ad.index[-1],interval,side,prob,cost,source,variant='boost' if boost else 'base')
                st.write('Recorded before intended entry.' if saved else 'Rejected: duplicate, expired or outside session.')
        st.caption('Calibrated scores are not proven profit probabilities. No live execution calls.')
    with connect() as db:
        if st.button('Evaluate previously recorded predictions'):
            st.write('New outcomes:',settle(db,s,ad,interval,source))
        log=report(db)
    st.caption('Local SQLite journal; free cloud filesystem can reset. Export regularly or configure a durable local volume. Records are prospective, not independently audited.')
    st.dataframe(log); st.download_button('Export prospective journal',log.to_csv(index=False),'prospective.csv')
    done=log.dropna(subset=['hit']); st.write({'resolved_predictions':len(done),'observed_net_positive_fraction':float(done.hit.mean()) if len(done) else None})
with st.expander('Optional FinBERT and Groq evidence assistant'):
    st.caption('Headline sentiment is context only; no historical point-in-time news training is claimed.')
    if st.button('Analyse recent headlines with FinBERT'):
        try: st.dataframe(sentiment(headlines(s.removesuffix('.NS')+' NSE stock India')))
        except Exception as ex: st.warning('FinBERT unavailable: install optional requirements-finbert.txt in a suitable runtime. '+str(ex)[:150])
    api=os.getenv('GROQ_API_KEY','')
    if not api:
        try: api=st.secrets.get('GROQ_API_KEY','')
        except Exception: pass
    modelname=st.text_input('Groq model ID',os.getenv('GROQ_MODEL','openai/gpt-oss-20b'))
    consent=st.checkbox('Allow sending numeric research evidence to Groq')
    if st.button('Explain model evidence'):
        if not api or not consent or not evidence6: st.info('Set GROQ_API_KEY in environment/secrets, consent, and run advanced analysis first.')
        else:
            try: st.write(explain(evidence6,api,modelname))
            except Exception as ex: st.error(str(ex)[:200])
