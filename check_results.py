"""Sanity-check completeness and consistency of the recorded outputs."""
import json,numpy as np
rows=[json.loads(s) for s in open('results/retrieval.jsonl')]; steer=[json.loads(s) for s in open('results/steering.jsonl')]; summary=json.load(open('results/summary.json')); fit=np.load('results/fit.local.npz'); valid=set(fit['test'][:50].tolist())
assert len(rows)==5*2*4*200 and len(steer)==50*3*2*2
assert all(1<=x['rank']<=200 and np.isfinite(x['cosine']) for x in rows)
assert all(x['word_index'] in valid and 0<=x['probability']<=1 and 0<=x['base_probability']<=1 and x['rank_improvement']==x['base_rank']-x['rank'] for x in steer)
for kind in ['j','unembed']:
 for method in ['rotation','random','no_rotation','ridge']:
  scores=[np.mean([r['rank']==1 for r in rows if r['seed']==seed and r['representation']==kind and r['method']==method]) for seed in range(5)]
  assert np.isclose(np.mean(scores),summary[kind][method]['top1_mean'])
for scale in [0.5,1.0]:
 for method in ['rotation','random']:
  g=[r for r in steer if r['scale']==scale and r['method']==method]; assert np.isclose(np.median([r['rank_improvement'] for r in g]),summary['steering'][f'{method}_{scale}']['median_rank_improvement'])
for i in [0,1]:
 d=np.load('results/model%d.npz'%i)
 assert np.isfinite(d['j']).all() and np.isfinite(d['unembed']).all()
if 'layers' in summary:
 layer_rows=[json.loads(line) for line in open('results/layer_retrieval.jsonl')]
 assert len(layer_rows)==3*5*60
 for layer in summary['layers']:
  g=[r for r in layer_rows if r['depth_fraction']==layer['depth_fraction']]
  assert np.isclose(np.mean([r['rank']==1 for r in g]),layer['top1_mean'])
json.dump({'status':'ok','retrieval_rows':len(rows),'steering_rows':len(steer),'checks':['finite vectors and cosine','row counts and rank bounds','steering uses held-out words','probability bounds','summary agrees with raw results']},open('results/checks.json','w'),indent=2)
print('Checks passed')
