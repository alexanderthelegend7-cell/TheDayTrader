import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import requests
import xml.etree.ElementTree as ET
from urllib.parse import quote
from engine import features,snapshot,backtest
st.set_page_config(page_title='TradeTrace AI Pro',page_icon='📈',layout='wide')
st.title('TradeTrace AI Pro'); st.caption('Independent NSE equity research terminal • No broker connection • No order execution')
st.warning('Research prototype. Free Yahoo data is unofficial and may be delayed, incomplete or unavailable. All actionable calls are disabled; research setups are not live trade recommendations. No verified predictive accuracy.')
DEFAULT='RELIANCE,TCS,INFY,HDFCBANK,ICICIBANK,SBIN,AXISBANK,LT,ITC,BHARTIARTL,MARUTI,TATAMOTORS,TATASTEEL,SUNPHARMA,NTPC,POWERGRID,ONGC,HINDUNILVR,BAJFINANCE,KOTAKBANK'
@st.cache_data(ttl=120,show_spinner=False)
def fetch(symbols,interval,period):
    return yf.download(list(symbols),interval=interval,period=period,group_by='ticker',auto_adjust=False,threads=4,progress=False,timeout=12)
def extract(data,s):
    if isinstance(data.columns,pd.MultiIndex):
        if s in data.columns.get_level_values(0): return data[s]
        if s in data.columns.get_level_values(1): return data.xs(s,axis=1,level=1)
        raise ValueError('Ticker missing')
    return data
@st.cache_data(ttl=600,show_spinner=False)
def news(q):
    url='https://news.google.com/rss/search?q='+quote(q+' when:2d')+'&hl=en-IN&gl=IN&ceid=IN:en'
    r=requests.get(url,timeout=12); r.raise_for_status(); root=ET.fromstring(r.content)
    return [{'Headline':x.findtext('title'),'Published':x.findtext('pubDate'),'Link':x.findtext('link')} for x in root.findall('./channel/item')[:15]]
with st.sidebar:
    st.header('Scanner settings'); syms=st.text_area('NSE symbols (comma separated)',DEFAULT); minutes=st.selectbox('Bar interval (minutes)',[5,15,30]); cost=st.number_input('Round-trip cost assumption (basis points)',0,200,20); run=st.button('Scan market',type='primary'); st.caption('Manual refresh; data cached for 120 seconds. Use privately and only where provider terms permit.')
symbols=tuple(dict.fromkeys(s.strip().upper().removesuffix('.NS')+'.NS' for s in syms.split(',') if s.strip()))[:50]
if run:
    if not symbols: st.error('Enter at least one symbol.'); st.stop()
    with st.spinner('Retrieving available bars…'):
        try:
            raw=fetch(symbols,f'{minutes}m','1mo'); frames={}; rows=[]
            for s in symbols:
                try:
                    d=features(extract(raw,s),minutes); frames[s]=d; rows.append({'Stock':s,**snapshot(d,minutes)})
                except Exception as e: rows.append({'Stock':s,'Signal':'NO TRADE','Status':str(e)[:160]})
            st.session_state['scan']=(frames,rows,minutes)
        except Exception as e: st.error(f'Data retrieval failed: {e}')
if 'scan' in st.session_state:
    frames,oldrows,scan_minutes=st.session_state['scan']; rows=[{'Stock':r['Stock'],**snapshot(frames[r['Stock']],scan_minutes)} if r['Stock'] in frames else r for r in oldrows]; table=pd.DataFrame(rows)
    if 'Score' in table: table=table.sort_values('Score',key=lambda x:x.abs(),ascending=False)
    st.subheader('Research scanner'); st.dataframe(table,hide_index=True,use_container_width=True); st.download_button('Export scan CSV',table.to_csv(index=False),'scan.csv')
    usable=[s for s,d in frames.items() if not d.empty]
    if usable:
        s=st.selectbox('Inspect stock',usable); d=frames[s]; tab1,tab2,tab3=st.tabs(['Chart & evidence','Historical simulation','News context'])
        with tab1:
            z=d.tail(120); fig=go.Figure(go.Candlestick(x=z.index,open=z.Open,high=z.High,low=z.Low,close=z.Close,name='OHLC'))
            for k in ['EMA9','EMA21','VWAP']: fig.add_scatter(x=z.index,y=z[k],name=k)
            fig.update_layout(xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True); st.dataframe(d[['RSI','MACD_hist','ATR','RVOL','Support','Resistance','Score','Signal']].tail(10))
            st.caption('Signed rule score −100 to +100; not a probability. Volume benchmark is previous 12 bars within session, not time-of-day adjusted.')
        with tab2:
            t=backtest(d,cost); st.caption('In-sample simulation, next-bar entry, 1.5 ATR stop and 2R target; stop first when both hit; no overlapping trades in this stock. Not a validated forecast.')
            if t.empty: st.info('No qualifying historical setups.')
            else:
                ret=t['Net return %']; a,b,c=st.columns(3); a.metric('Trades',len(t)); b.metric('Positive trades',f'{(ret>0).mean():.1%}'); c.metric('Mean net return',f'{ret.mean():.2f}%'); st.dataframe(t); st.download_button('Export simulation',t.to_csv(index=False),'backtest.csv')
        with tab3:
            if st.button('Fetch recent headlines'):
                try: st.dataframe(pd.DataFrame(news(s.removesuffix('.NS')+' NSE stock India')),column_config={'Link':st.column_config.LinkColumn('Source')})
                except Exception as e: st.error(f'News unavailable: {e}')
            st.caption('Headlines are unverified context only; not used in the score.')
else: st.info('Click Scan market to begin. No API keys or Zerodha credentials needed.')
st.divider(); st.caption('Data: Yahoo Finance via yfinance (personal research only, subject to terms); Google News RSS headlines. No licensed real-time feed, ML forecast, or automatic execution.')
