"""Audit the exported tables, independently of the generator."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from report import render

DAILY = 'date restaurant_id restaurant_category restaurant_capacity day_of_week month season is_weekend is_holiday festival_name event_count event_severity promotion_active is_closed bulk_order booking_count booked_guests walk_in_customers total_customers total_orders daily_revenue_inr rainfall_mm temperature_c split'
SCHEMA = {
    'daily_sales': DAILY,
    'food_intelligence': DAILY+' ingredient_id ingredient_name ingredient_applicable supply_disruption market_price_per_kg purchase_price_per_kg ingredient_consumption_kg ingredient_wastage_kg ingredient_cost_inr',
    'restaurants':'restaurant_id restaurant_category seats restaurant_capacity opening_hour closing_hour base_customers average_order_inr annual_growth event_sensitivity supplier_multiplier waste_rate unseen',
    'restaurant_ingredients':'restaurant_id ingredient_id ingredient_applicable grams_per_customer',
    'ingredients':'ingredient_id ingredient_name base_price_inr_kg volatility',
    'events':'event_id event_type scope restaurant_id ingredient_id announcement_date start_date end_date severity',
    'bookings':'restaurant_id created_date service_date requested cancelled declined confirmed booked_guests',
    'market_prices':'date ingredient_id market_price_per_kg supply_disruption'
}
TEXT = dict(restaurant_id=r'R[0-9]{3}|ALL',ingredient_id=r'I(?:0[1-9]|10)(?:\|I(?:0[1-9]|10))*|ALL',
    event_id=r'E[0-9]{6}', restaurant_category='Vegetarian|Biryani|South Indian|Multi-cuisine',
    ingredient_name='Rice|Wheat flour|Tomato|Onion|Potato|Chicken|Paneer|Cooking oil|Green chilli|Ginger',
    season='Cool|Summer|Monsoon',festival_name='None|Christmas|Diwali',split='(?:unseen|seen)_(?:future|history)',
    scope='market|city|restaurant',
    event_type='Republic Day|Independence Day|Christmas|Diwali|heavy_rain|cricket|city_fair|shortage|harvest|fuel_increase|closure|promotion|bulk_order')
for key in ['date','created_date','service_date','announcement_date','start_date','end_date']:
    TEXT[key] = r'[0-9]{4}-[0-9]{2}-[0-9]{2}'


def validate(c, out):
    checks = []
    def check(condition, label):
        if not condition:
            raise ValueError(label)
        checks.append(label)
    tables = {}
    for name,fields in SCHEMA.items():
        d = pd.read_csv(out/(name+'.csv'),keep_default_na=False)
        tables[name] = d
        check(list(d)==fields.split(),name+' matches the approved columns')
        for col in d:
            if col in TEXT:
                valid = d[col].astype(str).str.fullmatch(TEXT[col]).all()
            else:
                valid = pd.api.types.is_numeric_dtype(d[col]) and np.isfinite(d[col]).all()
            if not valid:
                raise ValueError(f'Unexpected value type or unapproved text in {name}.{col}')
    check(True,'Privacy check passed for all eight tables. Only approved categories, synthetic codes, dates and numeric measurements appear.')
    s,p,r,a,g,e,b,m = tables.values()
    dates = pd.date_range(c['start'],c['end']).strftime('%Y-%m-%d')
    venues = [f'R{i+1:03}' for i in range(sum(x['count'] for x in c['categories'].values()))]
    items = [f'I{i+1:02}' for i in range(10)]
    for table,keys in [('restaurants',{'restaurant_id':venues}),('ingredients',{'ingredient_id':items}),
                       ('restaurant_ingredients',{'restaurant_id':venues,'ingredient_id':items}),
                       ('market_prices',{'date':dates,'ingredient_id':items}),
                       ('daily_sales',{'restaurant_id':venues,'date':dates}),
                       ('food_intelligence',{'restaurant_id':venues,'date':dates,'ingredient_id':items})]:
        d = tables[table]
        check(pd.MultiIndex.from_frame(d[list(keys)]).equals(pd.MultiIndex.from_product(keys.values())),
              f'{table} has {len(d):,} unique rows with complete key coverage')
    check(p[DAILY.split()].equals(s.loc[s.index.repeat(10)].reset_index(drop=True)),
          'Repeated daily totals match daily_sales exactly')
    check((s.walk_in_customers+s.booked_guests==s.total_customers).all() and
          s.total_customers.between(0,s.restaurant_capacity).all() and
          s.total_orders.between(0,s.total_customers).all() and
          (s.loc[s.is_closed==1,'total_customers']==0).all() and
          ((s.daily_revenue_inr>0)==(s.total_orders>0)).all(),'Capacity, closure, customer and order checks passed')
    summed = b.groupby(['restaurant_id','service_date'])[['confirmed','booked_guests']].sum()
    check((b.created_date<=b.service_date).all() and (b.requested==b.cancelled+b.confirmed+b.declined).all()
          and np.array_equal(summed.reindex(pd.MultiIndex.from_arrays([s.restaurant_id,s.date]),fill_value=0),
                             s[['booking_count','booked_guests']]),'Bookings reconcile to service dates')
    check((e.announcement_date<=e.start_date).all() and (e.start_date<=e.end_date).all() and
          e.event_id.is_unique and ((e.scope=='restaurant')==(e.restaurant_id!='ALL')).all(),
          'Event dates, scope and identifiers agree')
    for kind,col in [('closure','is_closed'),('promotion','promotion_active'),('bulk_order','bulk_order')]:
        expected = {(row.restaurant_id,day) for row in e[e.event_type==kind].itertuples()
                    for day in pd.date_range(row.start_date,row.end_date).strftime('%Y-%m-%d')}
        check(expected==set(s.loc[s[col]==1,['restaurant_id','date']].itertuples(index=False,name=None)),
              kind+' flags match only targeted restaurant dates')
    check((p.purchase_price_per_kg>0).all() and (m.market_price_per_kg>0).all() and
          np.array_equal(p[['market_price_per_kg','supply_disruption']],
                         np.tile(m[['market_price_per_kg','supply_disruption']],(len(r),1))),
          'Positive supplier quotes and common prices across restaurants')
    qty = p.ingredient_consumption_kg+p.ingredient_wastage_kg
    check((p.ingredient_consumption_kg>=0).all() and (p.ingredient_wastage_kg>=0).all() and
          (qty[p.ingredient_applicable==0]==0).all() and
          (qty[(p.restaurant_category=='Vegetarian')&(p.ingredient_name=='Chicken')]==0).all() and
          (qty[p.total_customers==0]==0).all(),'Menu exclusions and zero-customer days use no ingredients')
    error = np.abs(qty*p.purchase_price_per_kg-p.ingredient_cost_inr)
    check(error.max()<=.00500001,'All costs reconcile to within half a paisa')
    check(set(r[r.unseen==1].restaurant_id)==set(c['unseen']) and
          (s.split.str.startswith('unseen')==s.restaurant_id.isin(c['unseen'])).all() and
          (s.split.str.endswith('future')==(s.date>=c['holdout_start'])).all(),
          'Time and restaurant holdouts are disjoint from training')
    corr = p.pivot(index=['date','ingredient_id'],columns='restaurant_id',values='purchase_price_per_kg')
    by_item = corr.groupby(level=1).apply(lambda x:x.corr().to_numpy()[np.triu_indices(len(r),1)].mean())
    check(by_item.min()>.5,f'Lowest mean supplier price correlation across restaurants is {by_item.min():.3f}')
    render(out,tables,checks)
    print(f'Passed {len(checks)} checks. {len(p):,} ingredient records, {len(e):,} events, {len(b):,} booking groups.')


if __name__=='__main__':
    root = Path(__file__).resolve().parent
    validate(json.loads((root/'config.json').read_text()),root/'data')
