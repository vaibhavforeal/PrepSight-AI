"""Package the trained model and final rolling features as an offline app."""
from train import ROOT, OUT, HORIZONS, CATEGORIES, inputs
import json
import numpy as np

d = inputs(ROOT/'data')
assert str(d['dates'][-1].date()) == '2025-12-31'
assert (d['events'].end_date <= '2025-12-31').all()
assert (d['bookings'].service_date <= '2025-12-31').all()
payload = dict(names=d['labels'].tolist(), venues=d['venues'], cuisine=d['category'].tolist(),
               cat=[CATEGORIES.index(c) for c in d['category']], capacity=d['capacity'].tolist())
for name in ['typical','kg','terms','waste','market','mean_price','fast']:
    payload[name] = d[name][-1].tolist()
weights = {}
for h in HORIZONS:
    with np.load(OUT/f'model_{h}d.npz') as m:
        weights[h] = [m['events_demand'].tolist(),m['events_price'].tolist()]
payload['weights'] = weights
html = (ROOT/'dashboard.template.html').read_text(encoding='utf8')
html = html.replace('__MODEL__',json.dumps(payload,separators=(',',':')))
(ROOT/'Dashboard.html').write_text(html,encoding='utf8')
