"""Score a CSV with id,completion. Omit the file to score the historical baseline."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

FIELDS = ['demand_kg','price_inr_per_kg','cost_inr']
ROOT = Path(__file__).resolve().parent/'Adaption'/'local_only'


def parse(text):
    try:
        record = json.loads(text)
        if not isinstance(record,dict) or set(record)!=set(FIELDS):
            return None
        values = [record[k] for k in FIELDS]
        if any(type(n) not in (int,float) or n<0 or not np.isfinite(float(n)) for n in values):
            return None
        return values if values[1]>0 else None
    except (ValueError,TypeError,OverflowError):
        return None


def score(split,filename=None):
    key = pd.read_csv(ROOT/f'{split}_key.csv',keep_default_na=False).set_index('id')
    actual = np.array([parse(v) for v in key.completion])
    if filename:
        outputs = pd.read_csv(filename,keep_default_na=False).set_index('id')
        if not outputs.index.is_unique or set(outputs.index)!=set(key.index):
            raise ValueError('Provide exactly one prediction for each prompt ID')
        parsed = [parse(v) for v in outputs.loc[key.index,'completion']]
        bad = [key.index[i] for i,v in enumerate(parsed) if v is None]
        if bad:
            raise ValueError(f'{len(bad)}/{len(key)} invalid completions. First IDs: {bad[:5]}. No rows discarded.')
        pred = np.array(parsed)
    else:
        pred = key[['naive_kg','naive_price','naive_cost']].to_numpy()
    groups = [('all',np.ones(len(key),bool)),('scheduled',key.scheduled==1)]
    for col in ('split','days'):
        groups.extend([(str(value),key[col]==value) for value in sorted(key[col].unique())])
    rows = []
    for label,mask in groups:
        err = np.abs(pred[mask]-actual[mask])
        pct = 100*err.sum(axis=0)/actual[mask].sum(axis=0)
        rows.append(dict(group=label,rows=int(mask.sum()),**dict(zip(FIELDS,pct))))
    return pd.DataFrame(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('file',nargs='?')
    parser.add_argument('--split',choices=['test','validation'],default='test')
    args = parser.parse_args()
    print('WAPE (%) for',args.file or 'four-weekday baseline')
    print(score(args.split,args.file).round(3).to_string(index=False))

