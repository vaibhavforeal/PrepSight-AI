const prepActions={
 promotion:'check promotional stock','bulk order':'confirm bulk quantities',
 cricket:'prepare for match traffic','city fair':'check fair attendance',closure:'pause purchasing',
 Diwali:'confirm festival deliveries',Christmas:'confirm festival deliveries',
 'Independence Day':'confirm festival deliveries','Republic Day':'confirm festival deliveries',none:'use regular prep'
};
function reviewPlan(raw){
 if(!Object.hasOwn(prepActions,raw.event)) throw Error('Unknown event');
 const fallback=raw.action!==prepActions[raw.event];
 return {event:raw.event,action:fallback?prepActions[raw.event]:raw.action,fallback}
}
function forecastV3([w,p],x){
 const dt=new Date(x.target+'T00:00:00Z'),day=dt.getUTCDay();
 const weekday=['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'][day];
 const events=[...new Set(x.events.length?x.events:['none'])];
 const r=Math.max(-.8,Math.min(1,x.weekday_mean/x.mean56-1));
 const ratio=w[weekday]+w[x.category]+events.reduce((s,k)=>s+w[k],0)+
  r*(w.r+((day===6||day===0)?w.weekend_r:0))+x.requests*(400*w.requests/x.capacity+w.bookings)+
  w.capacity*x.capacity/500+(x.days===1?w.near:0);
 const kg=events.includes('closure')?0:Math.max(0,ratio)*x.mean56;
 const a=2*Math.PI*((dt-Date.UTC(dt.getUTCFullYear(),0,1))/86400000+1)/365.25;
 const q=Math.log(x.last/x.price56),h=x.days;
 const price=h===1?x.last:x.price56*Math.exp(p[h+'bias']+p[h+'latest']*q+
  p[h+'recent']*Math.log(x.mean7/x.price56)+p[h+'shock']*Math.max(0,q-.18)+
  p['sin'+x.item]*Math.sin(a)+p['cos'+x.item]*Math.cos(a));
 const cost=kg*price*(1+x.waste/100);
 if(!Number.isFinite(cost)||price<=0)throw Error('Invalid forecast inputs');
 return {kg,price,cost}
}
// Node benchmark
const fs=require('fs');
const weights=JSON.parse(fs.readFileSync('Dashboard.html','utf8').match(/const M=(.*);/)[1]).weights;
const {rows,plans}=JSON.parse(fs.readFileSync(0,'utf8'));
const output=rows.map(x=>{
 const labels=x.events.split(', ');
 const plan=labels.map(n=>reviewPlan(plans[n]));
 const events=plan.map(a=>a.event);
 const {kg,price,cost}=forecastV3(weights,{...x,events});
 return {id:x.id,demand_kg:+kg.toFixed(3),price_inr_per_kg:+price.toFixed(2),cost_inr:+cost.toFixed(2),
  interpreted:events.join(', '),matched:events.join(', ')===x.events,
  plan:plan.map(a=>a.action).join(' | '),fallback:plan.some(a=>a.fallback)}
});
process.stdout.write(JSON.stringify(output));
