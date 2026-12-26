"""Legacy (pre-R40) leave-one-video-out two-order calibration scorer.

Kept strictly for historical reference against earlier development snapshots.
For the current paper (Section III-E, single-question symmetric two-order scoring
without cross-video statistics), use ``revision.single_symmetric`` instead.
"""
from collections import defaultdict
import numpy as np
def predict(rows):
    """Inputs: video id, native and reversed probabilities in original option order."""
    buckets=defaultdict(list)
    for i,r in enumerate(rows):
        buckets[len(r['a_probs'])].append(i)
    result=['']*len(rows)
    for ids in buckets.values():
        g=[rows[i] for i in ids]
        x=np.asarray([[r['a_probs'],r['reversal_mapped_probs'][::-1]] for r in g],dtype=float)
        l=np.log(np.maximum(x,1e-20))
        video=np.array([r.get('video',r.get('video_group')) for r in g])
        if None in video:raise ValueError('missing video id')
        _,idx=np.unique(video,return_inverse=True)
        sums=np.zeros((idx.max()+1,*l.shape[1:]))
        np.add.at(sums,idx,l)
        count=len(ids)-np.bincount(idx)[idx]
        bias=(l.sum(0)-sums[idx])/np.maximum(1,count[:,None,None])
        gap=np.diff(np.sort(x,axis=-1)[:,:,-2:],axis=-1)
        score=(l-bias)*gap/np.maximum(l.std(-1,keepdims=True),1e-9)
        proposed=(score[:,0]+score[:,1,::-1]).argmax(1)
        base=l[:,0]
        for j,i in enumerate(ids):
            k=proposed[j]
            if (base[j]>base[j,k]).sum()>=2:k=base[j].argmax()
            result[i]=chr(65+int(k))
    return result

if __name__ == "__main__":
    import sys, json
    with open(sys.argv[1], encoding="utf8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique question IDs and a nonempty run")
    for r in rows:
        x = np.asarray([r["a_probs"], r["reversal_mapped_probs"]])
        if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all() or (x < 0).any() or not np.allclose(x.sum(1),1):
            raise ValueError("Invalid probability vector")
    for r,a in zip(rows,predict(rows)):
        print(json.dumps({"id":r["id"], "answer":a}))
