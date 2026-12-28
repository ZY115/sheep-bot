"""Matched interventions from the fitting partition only, never test performance."""
import numpy as np
import sys
from foundation import WORK


def pairs(limit):
    rows=[]
    for k in range(0,limit,16):
        d=np.fromfile(WORK/'features'/(str(k)+'.bin'),'<i2').reshape(-1,440)
        d=d[d[:,0]%10!=9]
        x=d[:,24:].view('<f2')
        h=np.flatnonzero(np.r_[1,(d[:-1,0]!=d[1:,0])|(d[:-1,4]!=d[1:,4])])
        root=h.repeat(d[h,6].astype('i'))
        other=np.flatnonzero((d[:,8]<-24)&(root!=np.arange(len(root))))
        base=root[other]
        dx=[0,8,10,15,16,17]
        body=[79,80,81,94,99,101,103,104,105,106,107,108,109,270,271,293,294,295,309,328,329,350,355,392,395,403]
        post=[301,302,303,328,329]
        rows.append(np.concatenate([d[base][:,dx],d[other][:,dx],x[base][:,body],x[other][:,post]],1).astype('f'))
    return np.concatenate(rows)


def study(data):
    (key,act,e,g,l,t,_,other,e1,g1,l1,t1,now,pair,single,light,step,n,last,held,mixed,m,u,s,r,low,high,depth,slack,
     cap,hit,five,six,pile,opens,length,ml,ul,nd,ns,nc,nf,nx)=data.T
    def show(v,z):
        a=z&((key.astype(int)%10)!=9)
        if a.sum()<60:return
        d=(l1[a]==0).astype('i')-(l[a]==0).astype('i')
        print(v.ljust(17),str(len(d)).rjust(6),str((d>0).sum()).rjust(4),str((d<0).sum()).rjust(4),
              str(round(100*d.mean(),2)).rjust(6),str(round(float((l[a]-l1[a]).mean()),2)).rjust(6))
    print('comparison          n    +    -    pp  groups')
    for code,label in [(-101,'M'),(-103,'S'),(-102,'U')]:
        x=(act>=-24)&(act<1000)&(other==code)&(depth==0)&(cap==0)
        if code!=-101:x&=m==0
        for j in (3,4,5):
            show(label+str(j),x&(n==j))
            if code==-103:
                for k in (0,1,2):show(label+str(j)+' pairs'+str(k),x&(n==j)&(pair==k))
            if code==-101:
                show(label+str(j)+' tap + M',x&(n==j)&(ml>0))
                show(label+str(j)+' pile',x&(n==j)&(pile>0))
        show(label+' flat',x&(pair==0)&(single==0))
        show(label+' life',x&(r==1))
        show(label+' wash',x&(mixed==1))
        show(label+' exit',x&(nd>0))
        show(label+' 2+ exits',x&(nd>=2))
        show(label+' no route',x&(nd==0))
    for a,b in [(-101,-103),(-101,-102),(-102,-103),(-103,-102)]:
        z=(act==a)&(other==b)
        show(str(a)+' to '+str(b),z)
        if a!=-101:
            for k in (0,1,2,3):show('  pairs '+str(k),z&(pair==k))
            show('  undo 5 unique',z&(nx+nf>0))
            show('  life',z&(r==1))


if __name__=='__main__':study(pairs(int(sys.argv[1])))
