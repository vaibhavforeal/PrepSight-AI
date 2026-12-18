"""Numerical challenger. Fit only on full.csv. No answer keys in this module."""
from pathlib import Path
import json, re, sys
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'Adaption'
FIELDS=['demand_kg','price_inr_per_kg','cost_inr']
PATTERN=re.compile(r'Forecast (.*?) for one day at a (.*?) restaurant in Bengaluru\. As of ([\d-]+), target ([\d-]+) \((\w+), (\d+) days ahead\)\. Capacity (\d+) customers/day\. Scheduled events: (.*?)\. Booking requests known for target: (\d+)\. Past 56 days: mean daily use ([\d.]+) kg, waste ([\d.]+)% of usage\. Last four matching weekdays averaged ([\d.]+) kg\. Supplier INR/kg: latest ([\d.]+), 7-day mean ([\d.]+), 56-day mean ([\d.]+)\.')
def parse(prompts):
    x=prompts.str.extract(PATTERN)
    x.columns='item category origin target weekday days capacity events requests mean56 waste weekday_mean last mean7 price56'.split()
    if x.isna().any().any(): raise ValueError('Unrecognized prompt')

    for c in x.columns[5:]:
        if c!='events': x[c]=x[c].astype(float)
    return x

def features(x):
    event=x.events.str.replace(', ','|',regex=False).str.get_dummies()
    day=pd.get_dummies(x.weekday,dtype=float)
    cat=pd.get_dummies(x.category,dtype=float)
    items=pd.get_dummies(x.item,dtype=float)
    weekend=x.weekday.isin(['Saturday','Sunday']).astype(float)
    requests=x.requests*400/x.capacity
    r=(x.weekday_mean/x.mean56-1).clip(-.8,1)
    demand=pd.concat([day,cat,event, pd.DataFrame(dict(r=r,requests=requests,
        bookings=x.requests,weekend_r=weekend*r,capacity=x.capacity/500,
        near=(x.days==1).astype(float)))],axis=1)
    a=2*np.pi*pd.to_datetime(x.target).dt.dayofyear/365.25
    price=[]
    for h in (1,7,14,30):
        flag=(x.days==h).astype(float)
        z=pd.DataFrame(dict(bias=flag,latest=flag*np.log(x.last/x.price56),
            recent=flag*np.log(x.mean7/x.price56),shock=flag*np.maximum(0,np.log(x.last/x.price56)-.18)))
        price.append(z.add_prefix(str(h)))
    for name,v in [('sin',np.sin(a)),('cos',np.cos(a))]:
        price.append(items.mul(v,axis=0).add_prefix(name))
    return demand,pd.concat(price,axis=1)

def robust(X,y,penalty):
    A=X.to_numpy(float)
    weight=np.ones(len(y))
    for _ in range(8):
        B=A.T*weight
        beta=np.linalg.solve(B@A+penalty*np.eye(A.shape[1]),B@y)
        err=np.abs(y-A@beta)
        weight=np.minimum(1,np.median(err)/np.maximum(err,1e-8))
    return beta

def predict(train,prompts):
    x=parse(train.prompt)
    y=pd.DataFrame(train.completion.map(json.loads).tolist())
    t=parse(prompts)
    design=features(x)
    test=features(t)
    out=[]
    for i,(target,penalty) in enumerate([(y.demand_kg/x.mean56,1.),(np.log(y.price_inr_per_kg/x.price56),.2)]):
        beta=robust(design[i],target.to_numpy(),penalty)
        out.append(test[i].reindex(columns=design[i].columns,fill_value=0).to_numpy(float)@beta)
    kg=np.where(t.events.str.contains('closure'),0,np.maximum(0,out[0])*t.mean56)
    price=np.where(t.days==1,t["last"],t.price56*np.exp(out[1]))
    return pd.DataFrame(dict(demand_kg=kg,price_inr_per_kg=price,cost_inr=kg*price*(1+t.waste/100))).round(dict(demand_kg=3,price_inr_per_kg=2,cost_inr=2))

if __name__=='__main__':
    split=sys.argv[1]
    assert split in ('validation','test','audit')
    prompts=pd.read_csv(DATA/'local_only'/f'{split}_prompts.csv')
    pred=predict(pd.read_csv(DATA/'upload/full.csv'),prompts.prompt)
    pred.insert(0,'id',prompts.id)
    pred.to_csv(ROOT/f'numeric_{split}.csv',index=False)



