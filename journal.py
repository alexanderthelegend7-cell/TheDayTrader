"""Local append-only forecast records; outcomes are stored separately, never backdated."""
import sqlite3, os
import pandas as pd
from advanced import VERSION

def connect(path=None):
    db=sqlite3.connect(path or os.getenv('TRADETRACE_DB','tradetrace.sqlite3'))
    db.execute('CREATE TABLE IF NOT EXISTS forecasts (id INTEGER PRIMARY KEY, symbol TEXT, bar TEXT, recorded TEXT, minutes INTEGER, side INTEGER, score REAL, cost REAL, version TEXT, source TEXT, UNIQUE(symbol,bar,minutes,version))')
    db.execute('CREATE TABLE IF NOT EXISTS outcomes (id INTEGER PRIMARY KEY, checked TEXT, gross REAL, net REAL, hit INTEGER)'); db.commit(); return db

def record(db,symbol,bar,minutes,side,score,cost,source,now=None,variant='base'):
    bar=pd.Timestamp(bar).tz_convert('Asia/Kolkata'); now=pd.Timestamp.now(tz='Asia/Kolkata') if now is None else pd.Timestamp(now).tz_convert('Asia/Kolkata')
    entry=bar+pd.Timedelta(minutes=2*minutes); finish=bar+pd.Timedelta(minutes=5*minutes)
    if not (bar+pd.Timedelta(minutes=minutes)<=now<entry) or finish.date()!=bar.date() or finish.time()>pd.Timestamp('15:30').time() or bar.weekday()>=5 or bar.time()<pd.Timestamp('09:15').time() or side not in (-1,1): return False
    with db:
        cur=db.execute('INSERT OR IGNORE INTO forecasts(symbol,bar,recorded,minutes,side,score,cost,version,source) VALUES(?,?,?,?,?,?,?,?,?)',(symbol,bar.isoformat(),now.isoformat(),minutes,side,score,cost,VERSION+'-'+variant,source))
    return cur.rowcount==1

def settle(db,symbol,d,minutes,source,now=None):
    now=pd.Timestamp.now(tz='Asia/Kolkata') if now is None else pd.Timestamp(now).tz_convert('Asia/Kolkata'); count=0
    for id,bar,side,cost in db.execute('SELECT f.id,bar,side,cost FROM forecasts f LEFT JOIN outcomes o ON f.id=o.id WHERE o.id IS NULL AND symbol=? AND minutes=? AND source=?',(symbol,minutes,source)).fetchall():
        t=pd.Timestamp(bar); times=[t+pd.Timedelta(minutes=j*minutes) for j in range(1,5)]
        if now<times[-1]+pd.Timedelta(minutes=minutes) or not all(k in d.index for k in times): continue
        gross=float(d.loc[times[-1],'Close']/d.loc[times[1],'Open']-1); net=side*gross-cost/10000
        with db: db.execute('INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?,?)',(id,now.isoformat(),gross,net,int(net>0)))
        count+=1
    return count

def report(db):
    return pd.read_sql_query('SELECT f.*,o.checked,o.gross,o.net,o.hit FROM forecasts f LEFT JOIN outcomes o ON f.id=o.id ORDER BY recorded',db)
