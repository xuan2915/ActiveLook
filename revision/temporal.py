"""Select scales using only the question, duration, and proposal geometry."""
import re

CLOCK = re.compile(r"(?<!\d)(?:(\d+):)?(\d{1,2}):(\d{2})(?:[.:](\d{3}))?(?!\d)")
COMPOUND = re.compile(r"\b(\d+)(?:th|st|nd|rd)?\s*minutes?\s*(?:and\s*)?(\d+)(?:th|st|nd|rd)?\s*seconds?\b")
SINGLE = re.compile(r"\b(?:at|in|around|during|from|to|by)\s+(?:the\s+)?(\d+)(st|nd|rd|th)?[ -]*(minute|second)s?\b")
RANGE = re.compile(r"\b(?:from|between)\s+(seconds?\s+)?(\d+)(?:st|nd|rd|th)?\s+(?:to|and)\s+(\d+)(?:st|nd|rd|th)?(?(1)|\s+seconds?)\b")
EARLY = re.compile(r"\b(?:beginning|start of the video|opening scene|first(?![- ]person|[- ]hand|[- ]floor|[- ]row|[- ]place|[- ]half|[- ]round)|earliest)\b")
LATE = re.compile(r"\b(?:end of the video|ending scene|last(?![- ]name|[- ]year|[- ]round)|latest)\b")

def cue(question):
    q=question.lower().split(" 1. ")[0]
    if not re.search(r"\b(?:clock|game time|timer|scoreboard)\b",q):
        ts=[3600*int(h or 0)+60*int(m)+int(s)+int(ms or 0)/1000
            for h,m,s,ms in CLOCK.findall(q) if int(s)<60 and (not h or int(m)<60)]
        if not ts:
            ts=[60*int(m)+int(s) for m,s in COMPOUND.findall(q) if int(s)<60]
        if not ts and (match:=RANGE.search(q)):
            ts=[int(match[2]),int(match[3])]
        if not ts and (match:=SINGLE.search(q)):
            val=int(match[1])
            if match[3]=='minute':
                ts=[max(0,val-1)*60,val*60] if match[2] else [val*60]
            else:
                ts=[val]
        if not ts and (match:=re.search(r"\b(?:at|from|to)\s+second\s+(\d+)\b",q)):
            ts=[int(match[1])]
        if not ts and (match:=re.search(r"\bfirst (\d+) seconds\b",q)):
            ts=[0,int(match[1])]
        if ts:
            return ('absolute',min(ts),max(ts))
    direction=int(bool(LATE.search(q)))-int(bool(EARLY.search(q)))
    return ('relative',direction,direction) if direction else ('none',0,0)


import numpy as np
import time

def read_frames(video,lo,hi):
    import av
    times=[]
    frames=[]
    with av.open(str(video)) as f:
        s=f.streams.video[0]
        s.thread_count=1
        start=s.start_time or 0
        f.seek(int(max(0,lo-1)/float(s.time_base))+start,stream=s,backward=True)
        for fr in f.decode(s):
            if fr.pts is None:continue
            t=(fr.pts-start)*float(s.time_base)
            if t>hi+1:break
            if t<lo-1:continue
            times.append(t)
            frames.append(fr.reformat(width=64,height=36,format='rgb24').to_ndarray())
    if len(times)<2:raise ValueError((video,lo,hi,len(times)))
    return np.array(times), np.array(frames,dtype=np.float32)

def radius(a,b):
    # Round the temporal footprint up to a power-of-two number of source frames.
    return 2**int(np.ceil(np.log2(max(8,3*(b-a)))))/6.

def observe(item,center,rad):
    tic=time.monotonic()
    dur=item['duration']
    lo,hi=max(0.,center-rad),min(dur,center+rad)
    times,frames=read_frames(item['video'],max(0,center-2*rad),min(dur,center+2*rad))
    d=np.abs(np.diff(frames,axis=0)).mean(axis=(1,2,3))
    edge=(times[1:]+times[:-1])/2
    # Normalize by the local motion floor. The search radius scales with query extent.
    floor=max(1.,float(np.median(d)))
    def snap(target,side):
        distance=np.abs(edge-target)/rad
        ok=(distance<=.5)&((edge-center)*side>0)
        if not np.any(ok):return target
        strength=np.where(ok,np.log1p(d/floor)-2*distance,-np.inf)
        return float(edge[np.argmax(strength)])
    return dict(center=center,radius=rad,box=[lo,hi],visual=[snap(lo,-1),snap(hi,1)],
                n_frames=len(times),elapsed=time.monotonic()-tic)

def interval(question, video, duration):
    kind, start, end = cue(question)
    if kind != 'absolute' or end > duration:
        return None
    item = dict(video=video, duration=duration)
    return observe(item, (start+end)/2, radius(start,end))['visual']
