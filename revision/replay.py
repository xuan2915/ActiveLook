"""Replay saved, verified intervals. Usage: python replay.py ordinary.json"""
import json, sys
from pathlib import Path
import numpy as np
from frozen import arm,select_span

def iou(z,gt):
    a,b=z
    x=sum(max(0,min(b,r)-max(a,l)) for l,r in gt)
    return 100*x/(b-a+sum(r-l for l,r in gt)-x)

def replay(t):
    p=t["pred"]
    fallback=p[0]
    c=t["combo_trace"]
    if not t.get("conf_verifier"):
        return [iou(fallback,t['span'])]*5
    # Restore the order before the winning interval was moved to index zero.
    t=dict(t)
    for k in ('pred','conf_grounder','conf_verifier','scale_sources'):
        v=list(t[k])
        v.insert(c["rank"],v.pop(0))
        t[k]=v
    assert t['pred'][0]==c['before']
    assert select_span(arm(t))==fallback
    def best(src):
        ix=[i for i,x in enumerate(t["scale_sources"]) if x.startswith(src+"_rank")]
        if not ix:return fallback
        return select_span(arm(dict(t,**{k:[t[k][i] for i in ix] for k in ('pred','conf_verifier','scale_sources')})))
    options=[best('standard'),best('high_temporal'),t['pred'][int(np.argmax(t['conf_grounder']))],c['before'],fallback]
    return [iou(z,t['span']) for z in options]

if __name__=='__main__':
    rows=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    assert len(rows)==len({r['sample_index'] for r in rows})
    scores=np.array([replay(t) for t in rows])
    print(len(rows),dict(zip(['standard','temporal','grounder','verifier','weighted'],scores.mean(0).tolist())))
    print('no standard, no temporal',*[sum(not any(x.startswith(k+'_rank') for x in (t['scale_sources'] or [])) for t in rows) for k in ['standard','high_temporal']])
