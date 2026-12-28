"""Estimate public reveal frequencies from single board taps on the training split."""
from collections import Counter
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
counts=Counter()
seen=0
for case in range(2880):
    raw=memoryview((ROOT/'out/joint/samples'/(str(case)+'.bin')).read_bytes()).cast('h')
    i=0
    old=None
    while i<len(raw):
        a=raw[i+4:i+4+raw[i]];i+=4+raw[i]
        if old is not None and a[2]==old[2]+1 and a[4]==old[4]:
            def cards(s):
                d=10+s[3]+s[1]*2
                return [(s[p],s[p+1],s[p+3],s[p+4],s[p+5]) for p in range(d,len(s),6)]
            x,y=cards(old),cards(a)
            new={(u,v,t) for u,v,t,_,_ in y}
            vanished=[r for r in x if r[-1] and r[:3] not in new and r[0]<1000]
            if len(vanished)==1:
                first=vanished[0]
                u,v=first[:2]
                close=sum(not lit and abs(u-p)<8 and abs(v-q)<8 for p,q,k,h,lit in x)
                prev={(p,q,k) for p,q,k,h,lit in x}
                added=[lit for p,q,k,h,lit in y if (p,q,k) not in prev]
                key=(int(first[3]>0),int(v>=52),min(2,close),min(2,a[2]//90))
                counts[key]+=1
                counts[key+('lit',)]+=int(any(added))
                counts[key+('dim',)]+=int(0 in added)
                seen+=1
        old=a
out={}
for key in sorted(k for k in counts if len(k)==4):
    n=counts[key]
    out[''.join(map(str,key))]=[n,counts[key+('lit',)],counts[key+('dim',)]]
print(seen)
print(out)
(ROOT/'out/joint/exposure.json').write_text(json.dumps(out,indent=1)+'\n',newline='\n')
