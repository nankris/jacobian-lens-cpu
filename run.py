"""CPU pullbacks following Eqs. 1–2 of arXiv:2611.33304."""
import json,os,time
os.environ.setdefault('OMP_NUM_THREADS','4'); os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
torch.set_num_threads(4)
models=[('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2'),('EleutherAI/pythia-160m','50f5173d932e8e61f858120bcb800b97af589f46')]
contexts=['A quiet evening in the city brings people together.', 'The report described a familiar scene from daily life.']
words=json.load(open('words.local.json'))
limit=int(os.environ.get('MAX_WORDS',len(words))); words=words[:limit]
for mi,(name,rev) in enumerate(models):
 depth=os.environ.get('LAYER_FRACTION','0.5'); dest=('results/model%d.npz'%mi if depth=='0.5' else 'results/model%d_%s.npz'%(mi,depth))
 if os.environ.get('SKIP_EXISTING')=='1' and os.path.exists(dest):
  print('Skipping completed', dest, flush=True); continue
 t=time.monotonic(); tok=AutoTokenizer.from_pretrained(name,revision=rev); model=AutoModelForCausalLM.from_pretrained(name,revision=rev).eval()
 for p in model.parameters(): p.requires_grad_(False)
 layers=model.model.layers if mi==0 else model.gpt_neox.layers
 norm=model.model.norm if mi==0 else model.gpt_neox.final_layer_norm
 depth=os.environ.get('LAYER_FRACTION','0.5'); index=(len(layers)//2 if depth=='0.5' else int((len(layers)-1)*float(depth))); state={}
 def capture(m,args,out):
  x=out[0] if isinstance(out,tuple) else out; x=x.detach().requires_grad_(True); state['hidden']=x
  return (x,)+out[1:] if isinstance(out,tuple) else x
 def final(m,args): state['final']=args[0]
 a=layers[index].register_forward_hook(capture); b=norm.register_forward_pre_hook(final)
 rows=model.get_output_embeddings().weight.detach(); ids=[w['ids'][mi] for w in words]; u=rows[ids]*norm.weight.detach()
 if isinstance(norm,torch.nn.LayerNorm): u=u-u.mean(dim=1,keepdim=True)
 vectors=torch.zeros_like(u)
 for ci,context in enumerate(contexts):
  batch=tok(context,return_tensors='pt'); model(**batch,use_cache=False)
  for i in range(len(words)):
   grad=torch.autograd.grad((state['final']*u[i]).sum(),state['hidden'],retain_graph=True)[0]
   vectors[i]+=grad.mean(dim=(0,1)).detach()/len(contexts)
   if (i+1)%100==0: print(name,ci,i+1,'elapsed',round(time.monotonic()-t,1),flush=True)
 np.savez_compressed(dest,j=vectors.numpy(),unembed=u.numpy(),layer=index)
 a.remove();b.remove(); del model
