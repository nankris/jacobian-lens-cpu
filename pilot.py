"""Benchmark Eq. 1–2 pullbacks on a short self-authored context, CPU only."""
import json, time, resource, os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
models=[('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2'),('EleutherAI/pythia-160m','50f5173d932e8e61f858120bcb800b97af589f46')]
results=[]
for name,rev in models:
 start=time.monotonic(); tok=AutoTokenizer.from_pretrained(name,revision=rev); model=AutoModelForCausalLM.from_pretrained(name,revision=rev).eval()
 for p in model.parameters(): p.requires_grad_(False)
 layers=model.model.layers if hasattr(model,'model') else model.gpt_neox.layers
 norm=model.model.norm if hasattr(model,'model') else model.gpt_neox.final_layer_norm
 state={}
 def capture(m,args,out):
  x=out[0] if isinstance(out,tuple) else out
  x=x.detach().requires_grad_(True); state['hidden']=x
  return (x,)+out[1:] if isinstance(out,tuple) else x
 def final(m,args): state['final']=args[0]
 h1=layers[len(layers)//2].register_forward_hook(capture); h2=norm.register_forward_pre_hook(final)
 batch=tok('A quiet evening in the city brings people together.',return_tensors='pt'); t=time.monotonic(); model(**batch, use_cache=False)
 rows=model.get_output_embeddings().weight
 words=[' apple',' water',' house',' tree',' light',' book',' music',' time']
 measurements=[]
 for word in words:
  ids=tok.encode(word,add_special_tokens=False)
  if len(ids)!=1: continue
  u=rows[ids[0]].detach()*norm.weight.detach()
  if isinstance(norm,torch.nn.LayerNorm): u=u-u.mean()
  y=(state['final']*u).sum()
  t0=time.monotonic(); grad=torch.autograd.grad(y,state['hidden'],retain_graph=True)[0]
  v=grad.mean(dim=(0,1)); measurements.append({'word':word.strip(),'seconds':time.monotonic()-t0,'norm':v.norm().item()})
 results.append({'model':name,'revision':rev,'layer':len(layers)//2,'input_tokens':batch['input_ids'].shape[1], 'forward_seconds':time.monotonic()-t-sum(x['seconds'] for x in measurements), 'elapsed_seconds':time.monotonic()-start,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'measurements':measurements})
 h1.remove();h2.remove(); del model
 with open('results/pilot.json','w') as f: json.dump(results,f,indent=2)
 print(json.dumps(results[-1]),flush=True)
