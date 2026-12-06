import json,numpy as np
from scipy.linalg import svd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def unit(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
result=[]; rows=[]
for depth in ['0.25','0.5','0.75']:
 ds=[np.load('results/model%d%s.npz'%(i,'' if depth=='0.5' else '_'+depth)) for i in range(2)]
 a,b=[d['j'][:300].astype('float64') for d in ds]
 vals=[]
 for seed in range(5):
  perm=np.random.default_rng(seed).permutation(len(a));tr,te=perm[:240],perm[240:]; x=unit(a-a[tr].mean(0));y=unit(b-b[tr].mean(0));u,_,v=svd(x[tr].T@y[tr],full_matrices=False,check_finite=False); sim=unit(x[te]@u@v)@y[te].T; ranks=np.argsort(np.argsort(-sim,axis=1),axis=1)[np.arange(len(te)),np.arange(len(te))]+1; vals.append(float(np.mean(ranks==1)))
  rows.extend({'depth_fraction':float(depth),'seed':seed,'word_index':int(idx),'rank':int(ranks[i]),'cosine':float(sim[i,i])} for i,idx in enumerate(te))
 result.append({'n_words':len(a),'train_words':240,'test_words':60,'depth_fraction':float(depth),'model_layers':[int(ds[0]['layer']),int(ds[1]['layer'])],'top1_mean':float(np.mean(vals)),'top1_sd':float(np.std(vals,ddof=1)),'per_seed':vals})
with open('results/layer_retrieval.jsonl','w') as f:
 for row in rows: f.write(json.dumps(row)+'\n')
s=json.load(open('results/summary.json'));s['layers']=result;json.dump(s,open('results/summary.json','w'),indent=2)
fig,ax=plt.subplots(figsize=(6,4));ax.errorbar([r['depth_fraction'] for r in result],[r['top1_mean'] for r in result],yerr=[r['top1_sd'] for r in result],marker='o',capsize=4);ax.set_ylim(0,1.05);ax.set_xlabel('Approximate fraction of model depth');ax.set_ylabel('Held-out top-1 accuracy');fig.tight_layout();fig.savefig('results/layers.png',dpi=160)
