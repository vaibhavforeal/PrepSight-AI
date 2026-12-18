"""Package the trained model and final rolling features as an offline app."""
from train import ROOT, inputs
import sys
import pandas as pd

from numeric import parse, features, robust
import json
import numpy as np

d = inputs(ROOT/'data')
assert str(d['dates'][-1].date()) == '2025-12-31'
assert (d['events'].end_date <= '2025-12-31').all()
assert (d['bookings'].service_date <= '2025-12-31').all()
payload = dict(names=d['labels'].tolist(), venues=d['venues'], cuisine=d['category'].tolist(),
               kg=d['applicable'].tolist(),capacity=d['capacity'].tolist())
train=pd.read_csv(ROOT/'Adaption/upload/full.csv')
x=parse(train.prompt)
y=pd.DataFrame(train.completion.map(json.loads).tolist())
weights=[]
for X,target,penalty in zip(features(x),[y.demand_kg/x.mean56,np.log(y.price_inr_per_kg/x.price56)],[1.,.2]):
    assert X.columns.is_unique
    weights.append(dict(zip(X.columns,robust(X,target.to_numpy(),penalty))))
payload['weights']=weights
for key,arr,precision in [('mean56',d['demand'][-56:].mean(0),3),('last',d['price'][-1],2),
        ('mean7',d['price'][-7:].mean(0),2),('price56',d['price'][-56:].mean(0),2),
        ('waste',100*(d['waste'][-1]-1),2)]:
    payload[key]=arr.round(precision).tolist()
payload['weekday']= [d['demand'][np.where(d['dates'].weekday==i)[0][-4:]].mean(0).round(3).tolist()
                     for i in [6,0,1,2,3,4,5]]
html = (ROOT/'dashboard.template.html').read_text(encoding='utf8')
html = html.replace('__MODEL__',json.dumps(payload,separators=(',',':'),allow_nan=False))
html = html.replace('__ENGINE__',(ROOT/'v3_engine.js').read_text(encoding='utf8').split('// Node benchmark')[0])
(ROOT/'Dashboard.html').write_text(html,encoding='utf8')
