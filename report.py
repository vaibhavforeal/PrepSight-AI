"""Standalone HTML with inline SVG, requiring no network or plotting library."""
import pandas as pd
import numpy as np


def line(series, unit, color, highlight=None):
    low,high = series.min()*.96,series.max()*1.04
    xs = np.linspace(75,774,len(series))
    ys = 195-165*(series-low)/(high-low)
    parts = ['<svg viewBox="0 0 830 245" role="img" aria-label="'+unit+'">']
    if highlight:
        a,b = highlight
        parts.append(f'<rect x="{xs[a]}" y="20" width="{xs[b]-xs[a]}" height="175" fill="#fce5cc"/>')
    for y in [30,85,140,195]:
        value = high-(y-30)/165*(high-low)
        parts.append(f'<path d="M75 {y} H774" stroke="#dde5df"/><text x="66" y="{y+5}" text-anchor="end">{value:,.1f}</text>')
    coords = ' '.join(f'{x:.2f},{y:.2f}' for x,y in zip(xs,ys))
    parts.append(f'<polyline points="{coords}" stroke="{color}" fill="none" stroke-width="3" stroke-linejoin="round"/>')
    for i,(label,x,y,v) in enumerate(zip(series.index,xs,ys,series)):
        parts.append(f'<circle cx="{x}" cy="{y}" r="3.5" fill="{color}"><title>{label} · {v:,.2f} {unit}</title></circle>')
        if i in np.linspace(0,len(xs)-1,6).round().astype(int):
            parts.append(f'<text x="{x}" y="224" text-anchor="middle">{label}</text>')
    return ''.join(parts)+'</svg>'


def shortage_chart(tables):
    m,e = tables['market_prices'],tables['events']
    shortages = e[e.event_type=='shortage'].sort_values('severity')
    if shortages.empty:
        return ''
    shock = shortages.iloc[-1]
    item = tables['ingredients'].set_index('ingredient_id').loc[shock.ingredient_id,'ingredient_name']
    price = m[m.ingredient_id==shock.ingredient_id].set_index('date').market_price_per_kg
    i = price.index.get_loc(shock.start_date)
    window = price.iloc[max(0,i-5):i+12].copy()
    idx = window.index.get_loc(shock.start_date)
    window.index = window.index.str[5:]
    return f"""<section><h2>{item} prices during a supply shortage</h2>
<p>The shaded dates mark the strongest simulated shortage, {shock.start_date} through {shock.end_date}. The market price in ₹/kg includes other overlapping effects. The horizontal axis shows month and day.</p>
{line(window,'INR/kg','#bd5819',(idx,window.index.get_loc(shock.end_date[5:])))}</section>"""


def render(out,tables,checks):
    p,s = tables['food_intelligence'],tables['daily_sales']
    cost = p.groupby('date').ingredient_cost_inr.sum()
    use = p.groupby('date').ingredient_consumption_kg.sum()
    monthly = use.groupby(use.index.str[:7]).mean()
    daily = s.groupby('date').total_customers.sum()
    categories = s.groupby('restaurant_category')
    rows = ''
    for name,d in categories:
        avg = d.total_customers.mean()
        festival = d[d.festival_name=='Diwali'].total_customers.mean()
        ratio = festival/avg-1
        rows += f'<tr><th>{name}</th><td>{d.restaurant_id.nunique()}</td><td>{avg:.1f}</td><td>{festival:.1f}</td><td>{ratio:+.1%}</td></tr>'
    bars = ''
    for name,v in p.groupby('ingredient_name').ingredient_cost_inr.sum().sort_values(ascending=False).items():
        share = v/cost.sum()
        bars += f'<div class="bar"><span>{name}</span><div style="width:{share*100:.2f}%"></div><b>{share:.1%}</b></div>'
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bengaluru · Synthetic restaurant data</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f5ee;color:#163e36;font:16px/1.55 system-ui}}
main{{max-width:940px;margin:auto;padding:4vw 3vw}}h1,h2,p{{margin:0 0 12px}}h1{{font:600 clamp(32px,5vw,50px) Georgia}}
small{{font-weight:700;letter-spacing:.12em}}section,details{{padding:3%;margin-top:20px;background:white;border-radius:14px;break-inside:avoid}}
.stats{{display:flex;flex-wrap:wrap;gap:24px;background:#143e36;color:white;justify-content:space-around}}
strong{{display:block;font-size:26px;color:#def49a}}svg{{width:100%}}text{{font:14px system-ui;fill:#365c55}}circle:hover{{r:6}}
table{{width:100%;border-collapse:collapse;font-size:clamp(11px,2vw,16px)}}th,td{{padding:8px 3px;text-align:right;border-bottom:1px solid #eee}}th:first-child{{text-align:left}}
.bar{{display:grid;grid-template-columns:105px 1fr 58px;align-items:center;gap:10px}}.bar div{{background:#258477;height:12px;border-radius:4px}}summary{{cursor:pointer;font-weight:bold}}
</style><main><small>BENGALURU · SYNTHETIC DATA · {daily.index[0]} — {daily.index[-1]}</small>
<h1>Restaurant demand and ingredient costs</h1>
<p>Simulated sales, weather and prices. These figures describe the generator and do not measure real businesses.</p>
<section class="stats"><div><strong>{s.restaurant_id.nunique()}</strong>restaurants</div><div><strong>{len(p):,}</strong>ingredient rows</div>
<div><strong>{daily.mean():,.0f}</strong>customers per day</div><div><strong>₹{cost.mean():,.0f}</strong>tracked cost per day</div></section>
<section><h2>Daily ingredient use</h2><p>Monthly average in kg per day across all restaurants, excluding waste. Hover over a point for its value.</p>
{line(monthly,'kg/day','#007e69')}</section>
{shortage_chart(tables)}
<section><h2>Diwali attendance by cuisine</h2><p>Average customers per restaurant per day. The comparison uses all days as the baseline and includes other influences such as weekends and closures.</p>
<table><tr><th>Cuisine</th><th>Venues</th><th>All days</th><th>Diwali</th><th>Change</th></tr>{rows}</table></section>
<section><h2>Share of tracked ingredient cost</h2><p>Includes waste. Each full row represents 100% of the ten-ingredient budget.</p>{bars}</section>
<details><summary>{len(checks)} validation checks passed · View privacy and quality results</summary>
<ul>{''.join('<li>'+x+'</li>' for x in checks)}</ul></details></main></html>"""
    (out.parent/'report.html').write_text(html,encoding='utf-8')
