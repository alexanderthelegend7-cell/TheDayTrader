"""Session-scoped research scanner; no orders or real-time feed certification."""
import pandas as pd
import numpy as np
from advanced import advanced_dataset, fit
from model import COLS

def eligibility(d, minutes, now):
    now=pd.Timestamp(now).tz_convert('Asia/Kolkata')
    if now.weekday()>=5 or not ('09:15'<=now.strftime('%H:%M')<'15:30'): return 'Outside regular weekday session'
    if d.empty: return 'No completed bars'
    t=d.index[-1]; delta=pd.Timedelta(minutes=minutes)
    if t.date()!=now.date() or not t+delta<=now<t+2*delta: return 'Stale or expired bar'
    if (t+5*delta).strftime('%H:%M')>'15:30' or (t+5*delta).date()!=t.date(): return 'Insufficient session time'
    return 'Eligible for research only'

def forecast(d, market, minutes, cost, boost=False):
    x=advanced_dataset(d,market,minutes,cost)
    latest=x.tail(1).dropna(subset=COLS)
    if latest.empty: return None
    # Freeze training/calibration to completed earlier sessions, never today's labels.
    clean=x[x.index.date<latest.index[-1].date()].dropna(subset=COLS+['label','return'])
    days=sorted(set(clean.index.date))
    if len(days)<10: return None
    cut=max(5,int(len(days)*.7)); tr=clean[np.isin(clean.index.date,days[:cut])]; ca=clean[np.isin(clean.index.date,days[cut:])]
    if len(tr)<150 or len(ca)<75: return None
    p=fit(tr,ca,latest,boost)
    return None if p is None else (int(p[0][0]),float(p[1][0]),bool(p[2][0]))
