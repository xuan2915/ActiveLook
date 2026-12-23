import random, time
import torch
import numpy as np
def prompt(r,p,order):
 question=r['question']; text=question+'\nOptions:'
 for j,i in enumerate(order):
  z=r['options'][i]; text+=f'\n({chr(65+j)}) '+(z[0].upper()+z[1:] if z else '[empty]')
 text+='\nPlease only give the best option.'
 v=r['descriptor']
 return p.apply_chat_template([{'role':'user','content':[v,{'type':'text','text':text}]}],add_generation_prompt=True)+'Best Option: (',v
def ids(p,text,letters):
 t=p.tokenizer;nn=t.encode(text,add_special_tokens=False)
 g=[tuple(t.encode(form,add_special_tokens=False)[0] for form in (c,' '+c)) for c in letters]
 for j,pp in enumerate(g):
  c=chr(65+j)
  for code,form in zip(pp,[c,' '+c]):
   assert t.decode([code])==form and t.encode(text+form,add_special_tokens=False)==nn+[code]
 return g
def run(m,processor,r,txt,v,g):
 seed=r['question_seed']; random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 dev=next(m.parameters()).device; torch.cuda.synchronize(dev);t0=time.perf_counter()
 data=processor(text=[txt],images=None,videos=[v],return_tensors='pt').to(dev)
 with m.disable_adapter(),torch.inference_mode():
  o=m.generate(**data,do_sample=False,temperature=None,top_p=None,top_k=None,repetition_penalty=None,max_new_tokens=1,return_dict_in_generate=True,output_scores=True)
 assert len(o.scores)==1
 lp=o.scores[0][0].float()
 probs=torch.stack([torch.logsumexp(lp[list(z)],0) for z in g]).softmax(0).cpu().tolist()
 raw=int(o.sequences[0,-1]);first=processor.tokenizer.decode([raw]).strip()
 torch.cuda.synchronize(dev)
 return probs,first,data['video_grid_thw'].detach().cpu().tolist(),int(data['input_ids'].shape[1]),time.perf_counter()-t0

def collect(model, processor, question, options, descriptor, frames, seed):
    """Return both probability vectors indexed by original answer letters."""
    r = dict(question=question, options=options, descriptor=descriptor, question_seed=seed)
    letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(options)]
    order = list(range(len(options)))
    out = []
    for permutation in [order, order[::-1]]:
        text, _ = prompt(r, processor, permutation)
        groups = ids(processor, text, letters)
        out.append(run(model, processor, r, text, frames, groups)[0])
    return dict(a_probs=out[0], reversal_mapped_probs=out[1][::-1])
