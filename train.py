"""Train or reuse small forecasting models. No external ML runtime required."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'forecasts'
HORIZONS = (1, 7, 14, 30)
CATEGORIES = ('Vegetarian','Biryani','South Indian','Multi-cuisine')
WINDOW = 56
RIDGE = 0.5


def avg(a, window=WINDOW):
    """Trailing mean through each forecast origin, along axis 0."""
    cs = np.cumsum(a, axis=0, dtype=float)
    cs[window:] -= cs[:-window].copy()
    return cs / np.minimum(np.arange(1,len(a)+1),window).reshape((-1,)+(1,)*(a.ndim-1))


def fit(x,y,mask):
    a = x[mask]
    reg = np.eye(a.shape[1])*RIDGE
    reg[0,0] = 0
    return np.linalg.solve(a.T@a+reg,a.T@y[mask])


def inputs(data):
    def read(name):
        return pd.read_csv(data/(name+'.csv'),keep_default_na=False)
    s = read('daily_sales').sort_values(['date','restaurant_id'])
    p = read('food_intelligence').sort_values(['date','restaurant_id','ingredient_id'])
    r = read('restaurants').sort_values('restaurant_id')
    g = read('ingredients').sort_values('ingredient_id')
    dates = pd.DatetimeIndex(s.date.unique())
    venues,items = r.restaurant_id.tolist(),g.ingredient_id.tolist()
    n,v,k = len(dates),len(venues),len(items)
    if n<WINDOW or not dates.equals(pd.date_range(dates[0],dates[-1])):
        raise ValueError('Need at least 56 continuous daily observations')
    for frame,keys,values in [(s,['date','restaurant_id'],[dates.strftime('%Y-%m-%d'),venues]),
                              (p,['date','restaurant_id','ingredient_id'],[dates.strftime('%Y-%m-%d'),venues,items])]:
        if not pd.MultiIndex.from_frame(frame[keys]).equals(pd.MultiIndex.from_product(values)):
            raise ValueError('Incomplete daily panel')
    def cube(field):
        return p[field].to_numpy().reshape(n,v,k)
    covers = s.total_customers.to_numpy().reshape(n,v)
    demand = cube('ingredient_consumption_kg')
    quote = cube('purchase_price_per_kg')
    market = cube('market_price_per_kg')[:,0,:]
    applicable = cube('ingredient_applicable')[0].astype(bool)
    return dict(dates=dates,venues=venues,items=items,labels=g.ingredient_name.to_numpy(),
        category=r.restaurant_category.to_numpy(), unseen=r.unseen.to_numpy().astype(bool),
        capacity=r.restaurant_capacity.to_numpy(), applicable=applicable,
        covers=covers,demand=demand,price=quote,cost=cube('ingredient_cost_inr'),
        typical=avg(covers), kg=avg(demand)/np.maximum(avg(covers)[:,:,None],1),
        waste=1+avg(cube('ingredient_wastage_kg'))/np.maximum(avg(demand),1e-8),
        terms=avg(quote/market[:,None,:]),market=market,mean_price=avg(market),
        fast=avg(market,7),events=read('events'),bookings=read('bookings'))


def known(d,h,targets):
    venues = d['venues']
    flags = {key:np.zeros((len(targets),len(venues))) for key in
             ('promotion','closure','bulk_order','cricket','city_fair','Diwali','Christmas',
              'Republic Day','Independence Day','requests')}
    # Only scheduled events use the published end date. Unexpected shocks
    # have no schedule feature, even if a later export reveals their duration.
    for row in d['events'].itertuples():
        if row.event_type not in flags or row.event_type=='requests':
            continue
        first = max(pd.Timestamp(row.start_date),pd.Timestamp(row.announcement_date)+pd.Timedelta(days=h))
        lo,hi = targets.searchsorted(first),targets.searchsorted(pd.Timestamp(row.end_date),'right')
        j = slice(None) if row.restaurant_id=='ALL' else venues.index(row.restaurant_id)
        flags[row.event_type][lo:hi,j] = 1
    b = d['bookings']
    service = pd.to_datetime(b.service_date)
    ok = (pd.to_datetime(b.created_date)+pd.Timedelta(days=h)<=service)&service.isin(targets)
    np.add.at(flags['requests'],(targets.get_indexer(service[ok]),pd.Index(venues).get_indexer(b.restaurant_id[ok])),
              b.requested[ok].to_numpy())
    return flags


def features(d,h,o,targets):
    f = known(d,h,targets)
    typical = d['typical'][o]
    base = [np.ones_like(typical),np.broadcast_to((targets.dayofweek>=5)[:,None],typical.shape)]
    extra = [100*f['requests']/typical,f['promotion'],f['bulk_order'],f['cricket']+f['city_fair'],
             f['Christmas'],f['Republic Day']+f['Independence Day']]
    extra += [f['Diwali']*(d['category']==cat) for cat in CATEGORIES]
    scheduled = sum(x for key,x in f.items() if key!='requests')>0
    market = d['market'][o]
    price = [np.ones_like(market), d['mean_price'][o]/market-1,d['fast'][o]/market-1]
    # Learn common event premiums per ingredient from pre-announced festivals.
    festive = f['Diwali'][:,0]+f['Christmas'][:,0]
    for delta in (1,2,3):
        festive += known_festival(d,targets,delta,h)
    premium = [festive[:,None]*(np.arange(market.shape[1])==j) for j in range(market.shape[1])]
    return (np.stack(base+extra,-1),np.stack(price+premium,-1),scheduled,
            f['closure'].astype(bool),f['requests'])


def known_festival(d,targets,delta,h):
    out = np.zeros(len(targets))
    for e in d['events'].itertuples():
        if e.event_type in ('Christmas','Diwali'):
            day = pd.Timestamp(e.start_date)-pd.Timedelta(days=delta)
            if day in targets and pd.Timestamp(e.announcement_date)<=day-pd.Timedelta(days=h):
                out[targets.get_loc(day)] = 1
    return out


def forecast(d,h,cutoff,model=None):
    n = len(d['dates'])
    train = model is None
    o = np.arange(WINDOW-1,n-h) if train else np.array([n-1])
    targets = d['dates'][o]+pd.Timedelta(days=h)
    x,z,scheduled,closed,requests = features(d,h,o,targets)
    typical = d['typical'][o]
    market = d['market'][o]
    if train:
        # Freeze weights at the first test origin. No target used here is later.
        eligible = targets<=cutoff-pd.Timedelta(days=h)
        mask = eligible[:,None]&~d['unseen'][None,:]
        y = d['covers'][o+h]/typical
        yp = d['market'][o+h]/market
        model = {}
        for key,a,b,valid in [('base',x[...,:2],z[...,:3],mask),
                              ('bookings',x[...,:3],z[...,:3],mask),('events',x,z,mask&~closed)]:
            model[key+'_demand'] = fit(a,y,valid)
            model[key+'_price'] = fit(b,yp,np.broadcast_to(eligible[:,None],yp.shape))
        np.savez_compressed(OUT/f'model_{h}d.npz',**model)
    predictions = {}
    for key in ('base','bookings','events'):
        wd,wp = model[key+'_demand'],model[key+'_price']
        customers = np.clip(typical*(x[...,:len(wd)]@wd),0,d['capacity'])
        if key=='events':
            customers[closed]=0
        kg = customers[:,:,None]*d['kg'][o]
        price = (market*np.maximum(.01,z[...,:len(wp)]@wp))[:,None,:]*d['terms'][o]
        predictions[key] = (kg,price,kg*price*d['waste'][o])
    if train:
        # Four most recent matching weekdays available at issue time.
        ix = o+h-7*((h+6)//7)
        kg = sum(d['demand'][ix-7*j] for j in range(4))/4
        price = d['price'][o]
        predictions['naive'] = (kg,price,kg*price*d['waste'][o])
        predictions['actual'] = tuple(d[field][o+h] for field in ('demand','price','cost'))
    return o,targets,scheduled,requests,predictions

def rows(d,h,o,dates,scheduled,requests,pred,mask):
    i,j,k = np.where(mask)
    frame = pd.DataFrame(dict(origin=d['dates'][o[i]],target=dates[i],days=h,
        restaurant_id=np.array(d['venues'])[j],ingredient=d['labels'][k],
        applicable=d['applicable'][j,k],scheduled=scheduled[i,j],known_requests=requests[i,j].astype(int)))
    for name,values in pred.items():
        for field,arr in zip(('kg','inr_per_kg','cost_inr'),values):
            frame[name+'_'+field] = arr[i,j,k].round(4)
    return frame


def evaluate(d,h,cutoff,metrics):
    o,dates,scheduled,requests,pred = forecast(d,h,cutoff)
    future = (dates>=cutoff)[:,None,None]
    unseen = d['unseen'][None,:,None]
    valid = d['applicable'][None,:,:]
    event = scheduled[:,:,None]
    for group,scope in [('seen_future',future&~unseen),('unseen_future',future&unseen),
                        ('unseen_history',~future&unseen)]:
        for band,subset in [('all',True),('scheduled',event),('ordinary',~event)]:
            mask = valid&scope&subset
            for name in ('naive','base','bookings','events'):
                for label,y,p in zip(('demand_kg','price_inr_kg','cost_inr'),pred['actual'],pred[name]):
                    actual = y[mask]
                    err = p[mask]-actual
                    if actual.sum()==0:
                        continue
                    metrics.append(dict(days=h,group=group,subset=band,model=name,target=label,
                        rows=len(err),wape_pct=100*np.abs(err).sum()/actual.sum(),
                        mae=np.abs(err).mean(),bias_pct=100*err.sum()/actual.sum()))
    return rows(d,h,o,dates,scheduled,requests,pred,np.broadcast_to(future,pred['actual'][0].shape))


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict',action='store_true',help='Reuse weights from the latest date in --data')
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--events',type=Path,help='Additional scheduled events CSV for prediction')
    args = parser.parse_args()
    if args.events and not args.predict:
        parser.error('Use --predict for scenarios')
    OUT.mkdir(exist_ok=True)
    d = inputs(args.data)
    cutoff = pd.Timestamp(json.loads((ROOT/'config.json').read_text())['holdout_start'])
    if args.predict:
        if args.events:
            extra = pd.read_csv(args.events)
            d['events'] = pd.concat([d['events'],extra],ignore_index=True)
        frames = []
        for h in HORIZONS:
            with np.load(OUT/f'model_{h}d.npz') as model:
                result = forecast(d,h,cutoff,model)
            frames.append(rows(d,h,*result,np.ones((1,*d['applicable'].shape),bool)))
        path = OUT/('scenario.csv' if args.events else 'next_dates.csv')
        pd.concat(frames).to_csv(path,index=False)
        print(path)
        return
    metrics = []
    frames = [evaluate(d,h,cutoff,metrics) for h in HORIZONS]
    pd.concat(frames).to_csv(OUT/'backtest.csv.gz',index=False)
    scores = pd.DataFrame(metrics)
    scores.to_csv(OUT/'metrics.csv',index=False,float_format='%.6f')
    print(scores.query("group=='seen_future' and target!='price_inr_kg'").pivot(
        index=['days','subset','target'],columns='model',values='wape_pct').round(2))


if __name__=='__main__':
    run()
