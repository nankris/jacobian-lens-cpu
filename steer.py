"""Last-position intervention with held-out rotated J-lens directions."""
import json,os
os.environ.setdefault('OMP_NUM_THREADS','4'); os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np,torch
from transformers import AutoTokenizer,AutoModelForCausalLM
torch.set_num_threads(4)
name='EleutherAI/pythia-160m'; rev='50f5173d932e8e61f858120bcb800b97af589f46'
tok=AutoTokenizer.from_pretrained(name,revision=rev); model=AutoModelForCausalLM.from_pretrained(name,revision=rev).eval()
words=json.load(open('words.local.json')); fit=np.load('results/fit.local.npz'); src=np.load('results/model0.npz')['j']; test=fit['test'][:50]
dirs=src[test]-fit['source_mean']; dirs=dirs/np.linalg.norm(dirs,axis=1,keepdims=True); dirs=dirs@fit['rotation']; dirs=dirs/np.linalg.norm(dirs,axis=1,keepdims=True)
rng=np.random.default_rng(42); rand=rng.normal(size=dirs.shape);rand/=np.linalg.norm(rand,axis=1,keepdims=True)
layer=model.gpt_neox.layers[len(model.gpt_neox.layers)//2]; prompts=['The following passage continues with', 'In the middle of the day, people saw', 'The next word in this sentence is']; rows=[]
for pi,prompt in enumerate(prompts):
 batch=tok(prompt,return_tensors='pt'); holder={}
 def measure(m,args,out): holder['norm']=(out[0] if isinstance(out,tuple) else out)[0,-1].norm().item()
 hook=layer.register_forward_hook(measure)
 with torch.no_grad(): base=model(**batch,use_cache=False).logits[0,-1].float()
 hook.remove(); radius=holder['norm']; basep=base.softmax(-1)
 for begin in range(0,len(test),10):
  indices=test[begin:begin+10]; batch_n=len(indices); targets=torch.tensor([words[int(idx)]['ids'][1] for idx in indices]); expanded={k:v.repeat(batch_n,1) for k,v in batch.items()}
  base_ranks=(base[None,:]>base[targets,None]).sum(dim=1)+1; base_probs=basep[targets]
  for scale in [0.5,1.0]:
   for method,vecs in [('rotation',dirs[begin:begin+10]),('random',rand[begin:begin+10])]:
    direction=torch.tensor(vecs,dtype=base.dtype)*radius*scale
    def inject(m,args,out):
     x=out[0] if isinstance(out,tuple) else out; x=x.clone(); x[:,-1,:]+=direction
     return (x,)+out[1:] if isinstance(out,tuple) else x
    hook=layer.register_forward_hook(inject)
    with torch.no_grad(): logits=model(**expanded,use_cache=False).logits[:,-1].float()
    hook.remove(); selected=logits[torch.arange(batch_n),targets]; ranks=(logits>selected[:,None]).sum(dim=1)+1; probs=logits.softmax(-1)[torch.arange(batch_n),targets]
    for j,idx in enumerate(indices):
     br=int(base_ranks[j]); rank=int(ranks[j]); bp=float(base_probs[j]); prob=float(probs[j]); rows.append({'prompt':pi,'word_index':int(idx),'scale':scale,'method':method,'base_rank':br,'rank':rank,'rank_improvement':br-rank,'base_probability':bp,'probability':prob,'probability_change':prob-bp})
  print('prompt',pi,'words',begin+batch_n,flush=True)
with open('results/steering.jsonl','w') as f:
 for x in rows: f.write(json.dumps(x)+'\n')
