"""Rebuild the synthetic Bengaluru panel. Run from any directory."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from validate import validate

ROOT = Path(__file__).resolve().parent


def generate(c, out):
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(c['seed'])
    u, pick, normal = rng.uniform, rng.choice, rng.normal
    days = pd.date_range(c['start'], c['end'])
    n = len(days)
    t = np.arange(n)
    dates = days.strftime('%Y-%m-%d').to_numpy()
    ids = [f'I{i:02}' for i in range(1, 11)]
    names = c['ingredients']
    k = len(ids)
    def save(name, data):
        pd.DataFrame(data).to_csv(out / (name+'.csv'), index=False, lineterminator='\n')

    save('ingredients', dict(ingredient_id=ids, ingredient_name=names,
                             base_price_inr_kg=c['inr_per_kg'], volatility=c['volatility']))
    monsoon = np.isin(days.month, [6,7,8,9,10])
    season = np.where(monsoon,'Monsoon',np.where(np.isin(days.month,[3,4,5]),'Summer','Cool'))
    rain = np.round((u(size=n)<np.where(monsoon,.65,.14))*rng.exponential(10,n),1)
    temp = np.round(25+3*np.cos(2*np.pi*(days.dayofyear.to_numpy()-108)/365)
                    -1.7*monsoon-.07*rain+normal(0,1.2,n),1)
    weekend = np.asarray(days.weekday>=5)
    events, profiles, recipes, bookings, sales, panel = [], [], [], [], [], []
    years = [t[days.year==y] for y in days.year.unique()]

    def event(kind, i, duration=1, severity=1, lead=0, item='ALL', venue='ALL', scope='city'):
        j = min(i+duration,n)
        events.append(dict(event_id=f'E{len(events)+1:06}', event_type=kind,
            scope='restaurant' if venue!='ALL' else scope, restaurant_id=venue,
            ingredient_id=item, announcement_date=(days[i]-pd.Timedelta(days=int(lead))).date(),
            start_date=dates[i], end_date=dates[j-1], severity=round(float(severity),3)))
        return slice(i,j)

    festivals = np.full(n,'None',object)
    holiday = np.zeros(n,bool)
    city = np.zeros(n)
    shocks = np.zeros((n,k))
    disruption = np.zeros((n,k),int)
    vegetables = [2,3,4,8,9]
    for i,d in enumerate(days):
        name = {'01-26':'Republic Day','08-15':'Independence Day','12-25':'Christmas'}.get(d.strftime('%m-%d'))
        if dates[i] in c['diwali_dates']:
            name = 'Diwali'
        if name:
            event(name,i,lead=180)
            holiday[i] = True
            if name in ('Christmas','Diwali'):
                festivals[i] = name
                shocks[max(0,i-3):i+1,[0,6,7]] += .06
            if name!='Diwali':
                city[i] += .17 if name=='Christmas' else .08
        if rain[i]>=20:
            severity = min(1,rain[i]/50)
            event('heavy_rain',i,severity=severity,item='|'.join(ids[a] for a in vegetables))
            city[i] -= .27*severity
            for lag,weight in enumerate([0,.05,.1,.07,.035]):
                if i+lag<n:
                    shocks[i+lag,vegetables] += severity*weight

    for ix in years:
        for kind in ('cricket','city_fair','shortage'):
            pool = ix[np.isin(days.month[ix],[4,5])] if kind=='cricket' else ix
            for i in pick(pool,c['annual_events'][kind],replace=False):
                s = u(.5,1)
                if kind=='shortage':
                    a = int(pick([2,3,4,5,7,8,9]))
                    span = event(kind,i,5,s,0,ids[a],scope='market')
                    disruption[span,a] = 1
                    shocks[i:i+8,a] += s*np.array([.2,.36,.52,.5,.4,.26,.13,.06])[:n-i]
                else:
                    event(kind,i,severity=s,lead=14)
                    city[i] += .16*s
        for kind,offset in [('harvest',45),('fuel_increase',195)]:
            i = ix[min(offset,len(ix)-1)]
            if kind=='harvest':
                span = event(kind,i,25,item='I03|I04|I05',scope='market')
                shocks[span,2:5] -= .16
            else:
                span = event(kind,i,30,scope='market')
                shocks[span] += np.linspace(.005,.04,span.stop-i)[:,None]

    def smooth(width):
        z = normal(0,1,(n,width))
        for i in range(1,n):
            z[i] = .94*z[i-1]+np.sqrt(1-.94**2)*z[i]
        return z
    noise = .85*smooth(k)+.42*smooth(1)
    log_price = (np.log1p(c['annual_inflation'])*t[:,None]/365+
                 np.asarray(c['volatility'])*(noise+.5*np.sin(t[:,None]*2*np.pi/365+np.arange(k))))
    market = np.round(c['inr_per_kg']*np.exp(log_price)*(1+shocks),2)
    keys = dict(date=np.repeat(dates,k),ingredient_id=np.tile(ids,n))
    save('market_prices',dict(**keys,market_price_per_kg=market.ravel(),
                             supply_disruption=disruption.ravel()))
    common = list(events)
    for cat,params in c['categories'].items():
        for number in range(params['count']):
            rid = f'R{len(profiles)+1:03}'
            low,high = params['covers']
            base = int(u(low, high*.86))
            seats = int(np.ceil(base/3))
            capacity = seats*5
            growth, sensitivity = round(u(.01,.08),3),round(u(.76,1.22),3)
            ticket = round(params['ticket']*u(.8,1.25),2)
            terms = round(u(.99,1.09)-base/5000,4)
            waste = round(u(.025,.095),4)
            profiles.append(dict(restaurant_id=rid, restaurant_category=cat,seats=seats,
                restaurant_capacity=capacity,opening_hour=7 if cat in ('South Indian','Vegetarian') else 11,
                closing_hour=int(pick([21,22,23])),base_customers=base,average_order_inr=ticket,
                annual_growth=growth,event_sensitivity=sensitivity,supplier_multiplier=terms,
                waste_rate=waste,unseen=int(rid in c['unseen'])))
            grams = np.round(params['grams']*u(.8,1.2,k),2)
            if cat=='South Indian' and number%2==0:
                grams[5]=0
            for a,item in enumerate(ids):
                recipes.append(dict(restaurant_id=rid,ingredient_id=item,
                    ingredient_applicable=int(grams[a]>0),grams_per_customer=grams[a]))
            start = len(events)
            promo, closed, bulk = np.zeros((3,n),int)
            for ix in years:
                for kind,flag,length,lead in [('closure',closed,1,3),('promotion',promo,3,7),('bulk_order',bulk,1,5)]:
                    pool = ix[(closed[ix]+promo[ix]+bulk[ix])==0]
                    for i in pick(pool,c['annual_events'][kind],replace=False):
                        flag[event(kind,i,length,lead=lead,venue=rid)] = 1
            counts, guests = np.zeros((2,n),int)
            for i in range(n):
                for lead in (1,7,21):
                    count = rng.poisson(c['booking_rate']*(1+.6*weekend[i])/3)
                    if not count:
                        continue
                    cancelled = count if closed[i] else rng.binomial(count,.1)
                    size = int(rng.integers(5,20))
                    accepted = min(count-cancelled,(capacity-guests[i])//size)
                    bookings.append(dict(restaurant_id=rid,created_date=(days[i]-pd.Timedelta(days=lead)).date(),
                        service_date=dates[i],requested=count,cancelled=cancelled,
                        declined=count-cancelled-accepted,confirmed=accepted,booked_guests=accepted*size))
                    counts[i] += accepted
                    guests[i] += accepted*size
            event_count, severity = np.zeros((2,n))
            for e in common+events[start:]:
                span = slice(days.get_loc(e['start_date']),days.get_loc(e['end_date'])+1)
                event_count[span] += 1
                severity[span] += e['severity']
            effect = city+params['diwali']*(festivals=='Diwali')+.25*promo+.32*bulk
            demand = base*(1+growth)**(t/365)*(1+c['weekend_lift']*weekend)
            demand *= np.maximum(.1,1+sensitivity*effect)*normal(1,.105,n)
            walk = np.clip(np.rint(demand),0,capacity-guests).astype(int)*(1-closed)
            customers = walk+guests
            orders = np.ceil(customers*u(.55,.83,n)).astype(int)
            revenue = np.round(orders*ticket*(1-.1*promo)*u(.93,1.07,n),2)
            split = np.where(dates>=c['holdout_start'],'future','history')
            daily = pd.DataFrame(dict(date=dates,restaurant_id=rid,restaurant_category=cat,
                restaurant_capacity=capacity,day_of_week=days.weekday,month=days.month,season=season,
                is_weekend=weekend.astype(int),is_holiday=holiday.astype(int),festival_name=festivals,
                event_count=event_count.astype(int),event_severity=severity.round(3),promotion_active=promo,
                is_closed=closed,bulk_order=bulk,booking_count=counts,booked_guests=guests,
                walk_in_customers=walk,total_customers=customers,total_orders=orders,daily_revenue_inr=revenue,
                rainfall_mm=rain,temperature_c=temp,split=np.char.add('unseen_' if rid in c['unseen'] else 'seen_',split.astype(str))))
            sales.append(daily)
            price = np.round(market*terms*u(.98,1.02,(n,k)),2)
            use = np.round(customers[:,None]*grams/1000*u(.84,1.16,(n,k)),3)
            loss = np.round(use*waste*u(.65,1.35,(n,k)),3)
            cost = (np.rint((use+loss)*1000).astype(int)*np.rint(price*100).astype(int)+500)//1000/100
            rows = daily.loc[daily.index.repeat(k)].reset_index(drop=True)
            rows['ingredient_id'] = keys['ingredient_id']
            rows['ingredient_name'] = np.tile(names,n)
            rows['ingredient_applicable'] = np.tile((grams>0).astype(int),n)
            for field,values in dict(supply_disruption=disruption,market_price_per_kg=market,
                    purchase_price_per_kg=price,ingredient_consumption_kg=use,
                    ingredient_wastage_kg=loss,ingredient_cost_inr=cost).items():
                rows[field] = values.ravel()
            panel.append(rows)
    for name,table in [('restaurants',profiles),('restaurant_ingredients',recipes),
                       ('events',events),('bookings',bookings),('daily_sales',pd.concat(sales)),
                       ('food_intelligence',pd.concat(panel))]:
        save(name,table)


if __name__=='__main__':
    config = json.loads((ROOT/'config.json').read_text())
    generate(config,ROOT/'data')
    validate(config,ROOT/'data')
