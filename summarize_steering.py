import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=[json.loads(s) for s in open('results/steering.jsonl')]; summary=json.load(open('results/summary.json')); summary['steering']={}
for scale in [0.5,1.0]:
 for method in ['rotation','random']:
  g=[r for r in rows if r['scale']==scale and r['method']==method]
  summary['steering'][f'{method}_{scale}']={'n':len(g),'median_rank_improvement':float(np.median([r['rank_improvement'] for r in g])),'mean_probability_change':float(np.mean([r['probability_change'] for r in g])),'fraction_rank_improved':float(np.mean([r['rank_improvement']>0 for r in g]))}
json.dump(summary,open('results/summary.json','w'),indent=2)
fig,ax=plt.subplots(figsize=(7,4))
bins=np.linspace(min(r['rank_improvement'] for r in rows if r['scale']==1),max(r['rank_improvement'] for r in rows if r['scale']==1),36)
for method in ['rotation','random']:
 v=[r['rank_improvement'] for r in rows if r['scale']==1 and r['method']==method]; ax.hist(v,bins=bins,alpha=.5,label=method)
ax.set_title('Steering at scale 1.0');ax.set_xlabel('Target rank improvement (positive is better)');ax.set_ylabel('Word-prompt cases');ax.legend();fig.tight_layout();fig.savefig('results/steering.png',dpi=160)
