import json
from wordfreq import top_n_list
from transformers import AutoTokenizer
models=[('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2'),('EleutherAI/pythia-160m','50f5173d932e8e61f858120bcb800b97af589f46')]
toks=[AutoTokenizer.from_pretrained(n,revision=r) for n,r in models]
words=[]
for word in top_n_list('en',40000):
 if not (word.isascii() and word.isalpha() and len(word)>=3 and word.islower()): continue
 ids=[t.encode(' '+word,add_special_tokens=False) for t in toks]
 if all(len(x)==1 for x in ids): words.append({'word':word,'ids':[x[0] for x in ids]})
 if len(words)==1000: break
assert len(words)==1000
with open('words.local.json','w') as f: json.dump(words,f)
print('Prepared',len(words),'shared single-token words')
