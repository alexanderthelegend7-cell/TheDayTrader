import yfinance as yf
from engine import features
from audit import feed_report
import json
r=yf.download('RELIANCE.NS',period='5d',interval='5m',auto_adjust=False,progress=False,timeout=15)
if r.columns.nlevels>1: r=r.xs('RELIANCE.NS',axis=1,level=1)
d=features(r,5)
print(json.dumps(feed_report(d,5),indent=2)); assert not d.empty, 'No usable historical data'
