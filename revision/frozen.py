import re
import numpy as np
def cues(q):
 q=q.lower().split(' 1.')[0].split('\n')[0]
 def has(s):return bool(re.search(r'\b(?:'+s+r')\b',q))
 broad=has('throughout|overall|times|sequence|order|entire|steps|all|different|both|first and last|in total')
 detail=has('letters?|text|colou?r|wearing|written|words?|screen|sign|clothes|read|number|shape|image|logo|pattern')
 event=has('before|after|while|when|then|during|immediately|next|moment|once')
 action=has('take|put|pick|press|hold|hand|hands|use|open|close|packed|holding')
 return broad,detail,event,action

def use_third(question):
 return bool(cues(question)[1])

def arm(r,masked=False):
 idx=[i for i,t in enumerate(r.get('scale_sources') or []) if not masked or t.startswith(('standard_rank','high_temporal_rank'))]
 if not idx or not r.get('conf_verifier'):
  return np.array(r['pred'][:1]),np.zeros(1),(0,r['duration'])
 p=np.asarray(r['pred'])[idx];v=np.asarray(r['conf_verifier'])[idx]
 a,b=p.T;dur=r['duration'];w=min(dur,90,max(32,.16*dur))
 starts=np.unique(np.clip(np.r_[a,b-w,(a+b-w)/2],0,dur-w))
 ov=np.maximum(0,np.minimum(starts[:,None]+w,b)-np.maximum(starts[:,None],a))/np.maximum(b-a,1e-6)
 weights=np.exp((v-v.max())/(v.std()+1e-6))
 x=starts[int(np.argmax(ov@weights))]
 return p,v,(x,x+w)
def select_span(pool,window=None):
 p,v,win=pool
 x,y=win if window is None else window
 a,b=p.T
 bonus=np.maximum(0,np.minimum(y,b)-np.maximum(x,a))/np.maximum(b-a,1e-6)
 return p[int(np.argmax(v+v.std()*bonus))].tolist()
