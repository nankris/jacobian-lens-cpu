"""Held-out word retrieval; means and sample standard deviations across splits."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import svd,solve
D=[np.load('results/model%d.npz'%i) for i in range(2)]
def unit(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def orth(a,b):
 u,_,vt=svd(a.T@b,full_matrices=False,check_finite=False,lapack_driver='gesdd'); return u@vt
out=[]; fits={}
for seed in range(5):
 rng=np.random.default_rng(seed); perm=rng.permutation(len(D[0]['j'])); tr,te=perm[:800],perm[800:]
 for typ in ['j','unembed']:
  a,b=D[0][typ].astype('float64'),D[1][typ].astype('float64'); ma=a[tr].mean(0); mb=b[tr].mean(0); a=unit(a-ma); b=unit(b-mb)
  R=orth(a[tr],b[tr]); random=orth(rng.normal(size=(len(tr),a.shape[1])),rng.normal(size=(len(tr),b.shape[1])))
  pad=np.zeros((a.shape[1],b.shape[1])); k=min(pad.shape); pad[np.arange(k),np.arange(k)]=1
  ridge=solve(a[tr].T@a[tr]+0.1*np.eye(a.shape[1]),a[tr].T@b[tr],assume_a='pos')
  for method,M in [('rotation',R),('random',random),('no_rotation',pad),('ridge',ridge)]:
   pred=unit(a[te]@M); target=b[te]; sim=pred@target.T; order=np.argsort(-sim,axis=1); ranks=np.argsort(order,axis=1)[np.arange(len(te)),np.arange(len(te))]+1
   for i,idx in enumerate(te): out.append({'seed':seed,'representation':typ,'method':method,'word_index':int(idx),'rank':int(ranks[i]),'cosine':float(sim[i,i])})
  if seed==0 and typ=='j': fits={'rotation':R,'source_mean':ma,'target_mean':mb,'test':te}
np.savez_compressed('results/fit.local.npz',**fits)
with open('results/retrieval.jsonl','w') as f:
 for row in out: f.write(json.dumps(row)+'\n')
summary={}
for typ in ['j','unembed']:
 summary[typ]={}
 for method in ['rotation','random','no_rotation','ridge']:
  group=[x for x in out if x['representation']==typ and x['method']==method]; vals=[]
  for seed in range(5):
   g=[x for x in group if x['seed']==seed]; vals.append([np.mean([x['rank']==1 for x in g]),np.mean([x['rank']<=5 for x in g]),np.mean([x['cosine'] for x in g])])
  vals=np.array(vals); summary[typ][method]={'top1_mean':float(vals[:,0].mean()),'top1_sd':float(vals[:,0].std(ddof=1)),'top5_mean':float(vals[:,1].mean()),'top5_sd':float(vals[:,1].std(ddof=1)),'cosine_mean':float(vals[:,2].mean()),'cosine_sd':float(vals[:,2].std(ddof=1))}
json.dump(summary,open('results/summary.json','w'),indent=2)
fig,ax=plt.subplots(figsize=(8,4)); methods=['rotation','ridge','random','no_rotation']; x=np.arange(4); width=.35
for i,typ in enumerate(['j','unembed']):
 ax.bar(x+(i-.5)*width,[summary[typ][m]['top1_mean'] for m in methods],width,yerr=[summary[typ][m]['top1_sd'] for m in methods],capsize=3,label={'j':'J-lens','unembed':'Unembedding'}[typ])
ax.set_xticks(x,['Rotation','Ridge','Random','Coordinate\npadding']); ax.set_ylabel('Held-out top-1 accuracy'); ax.legend();fig.tight_layout();fig.savefig('results/retrieval.png',dpi=160)
