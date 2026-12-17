"""Create a text-only supervised training set and a blind forecast benchmark."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from train import ROOT, inputs, known, HORIZONS, WINDOW
from validate import validate
from tempfile import TemporaryDirectory
from shutil import copyfile

DEST = ROOT/'Adaption'
TRAIN = DEST/'upload'
TEST = DEST/'local_only'
FIELDS = ['demand_kg','price_inr_per_kg','cost_inr']


def write(path, frame):
    frame.to_csv(path,index=False,lineterminator='\n')
    pd.testing.assert_frame_equal(pd.read_csv(path,keep_default_na=False),frame.reset_index(drop=True),check_dtype=False)


def main():
    config = json.loads((ROOT/'config.json').read_text())
    # Audit the exact inputs without rewriting the user's report.
    with TemporaryDirectory() as temp:
        source = Path(temp)/'data'
        source.mkdir()
        for path in (ROOT/'data').glob('*.csv'):
            copyfile(path,source/path.name)
        validate(config,source)
        d = inputs(source)
    for folder in (TRAIN,TEST):
        folder.mkdir(exist_ok=True,parents=True)
    dates = d['dates']
    rng = np.random.default_rng(42)
    # Assign one horizon to each outcome so it cannot be duplicated across tasks.
    horizon = rng.choice(HORIZONS,size=d['demand'].shape)
    rows = []
    for h in HORIZONS:
        flags = known(d,h,dates)
        scheduled = sum(v for k,v in flags.items() if k!='requests')>0
        for split,start,end,unseen,count,share in [
                ('train','2023-04-01','2025-03-31',False,3000,{1:.4,7:.4,14:.2,30:.1}[h]),
                ('validation','2025-05-01','2025-05-31',False,100,None),
                ('seen','2025-07-01','2025-12-31',False,100,None),
                ('unseen','2025-07-01','2025-12-31',True,100,None)]:
            pool = (horizon==h)&d['applicable']&(d['unseen']==unseen)[None,:,None]
            pool &= ((dates>=start)&(dates<=end))[:,None,None]
            picked = []
            bands = [(True,count)] if share is None else [
                (scheduled[:,:,None],round(count*share)),(~scheduled[:,:,None],count-round(count*share))]
            for band,size in bands:
                choices = np.argwhere(pool&band)
                picked.extend(choices[rng.choice(len(choices),size,replace=False)])
            for t,v,k in picked:
                o = t-h
                assert o>=WINDOW-1
                ix = t-7*((h+6)//7)-np.arange(4)*7
                assert ix.max()<=o
                weekday = d['demand'][ix,v,k].mean()
                qty = d['demand'][o-55:o+1,v,k].mean()
                quote = d['price'][o,v,k]
                waste = d['waste'][o,v,k]-1
                events = [key.replace('_',' ') for key,val in flags.items() if key!='requests' and val[t,v]]
                venue = d['venues'][v]
                item = d['labels'][k]
                day = dates[t].date().isoformat()
                origin = dates[o].date().isoformat()
                prompt = (
                    f'Forecast {item} for one day at a {d["category"][v]} restaurant in Bengaluru. '
                    f'As of {origin}, target {day} ({dates[t]:%A}, {h} days ahead). '
                    f'Capacity {d["capacity"][v]} customers/day. Scheduled events: {", ".join(events) or "none"}. '
                    f'Booking requests known for target: {int(flags["requests"][t,v])}. '
                    f'Past 56 days: mean daily use {qty:.3f} kg, waste {100*waste:.2f}% of usage. '
                    f'Last four matching weekdays averaged {weekday:.3f} kg. '
                    f'Supplier INR/kg: latest {quote:.2f}, 7-day mean {d["price"][o-6:o+1,v,k].mean():.2f}, '
                    f'56-day mean {d["price"][o-55:o+1,v,k].mean():.2f}. '
                    'Return only JSON numbers for demand_kg (net), price_inr_per_kg and cost_inr (including waste).')
                actual = dict(zip(FIELDS,[float(d[key][t,v,k]) for key in ('demand','price','cost')]))
                assert min(actual.values())>=0 and actual[FIELDS[1]]>0
                rows.append(dict(split=split,restaurant_id=venue,origin=origin,target=day,days=int(h),
                    ingredient=item,scheduled=int(bool(events)),events='|'.join(events),
                    prompt=prompt,completion=json.dumps(actual,allow_nan=False,separators=(',',':')),
                    naive_kg=weekday,naive_price=quote,naive_cost=weekday*quote*(1+waste)))
    df = pd.DataFrame(rows).sample(frac=1,random_state=42).reset_index(drop=True)
    assert df.prompt.is_unique and not df.duplicated(['restaurant_id','target','ingredient']).any()
    assert set(df[df.split=='unseen'].restaurant_id)==set(config['unseen'])
    assert not df[df.split!='unseen'].restaurant_id.isin(config['unseen']).any()
    assert df[df.split=='train'].target.max()<df[df.split=='validation'].origin.min()
    assert df[df.split=='validation'].target.max()<df[df.split=='seen'].origin.min()
    df.insert(0,'id',[f'S{i:05}' for i in range(len(df))])
    train = df[df.split=='train']
    pilot = train.groupby('days').head(300)
    stats = {}
    for name,part in [('pilot',pilot),('full',train)]:
        assert part.ingredient.nunique()==10 and part.restaurant_id.nunique()==20
        write(TRAIN/f'{name}.csv',part[['prompt','completion']])
        stats[name]=dict(rows=len(part),scheduled=int(part.scheduled.sum()),by_horizon=part.days.value_counts().to_dict())
    write(TEST/'training_index.csv',train.drop(columns=['prompt','completion']).assign(in_pilot=train.index.isin(pilot.index)))
    for name,part in [('validation',df[df.split=='validation']),('test',df[df.split.isin(['seen','unseen'])])]:
        write(TEST/f'{name}_prompts.csv',part[['id','prompt']])
        write(TEST/f'{name}_key.csv',part.drop(columns='prompt'))
        stats[name]=dict(rows=len(part),scheduled=int(part.scheduled.sum()),by_group=part.split.value_counts().to_dict())
    stats['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in TRAIN.glob('*.csv')}
    (DEST/'audit.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(stats)


if __name__=='__main__':
    main()
