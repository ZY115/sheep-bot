"""Split public packets and legal candidates from training labels on the host."""
from foundation import WORK,sha,sha256,Path,sys,json
import struct,numpy as np
from time import perf_counter

WIDTH=416
KEY=struct.Struct('<4i')


def read(body):
    p=0;n=0
    inputs=[];keys=[];actions=[]
    while p<len(body):
        game,length,m,first=KEY.unpack_from(body,p);p+=16
        assert 10<=length<=WIDTH and 2<=m<=14
        raw=np.frombuffer(body,'<i2',length,p)
        p+=length*2
        assert 0<=raw[0]<=56 and 1<=raw[1]<=24 and 0<=raw[3]<=6
        assert length==10+raw[3]+raw[1]*2+raw[0]*6
        inputs.append(raw)
        choices=np.ndarray((m,),'<i2',body,offset=p,strides=(32,))
        assert choices[0]==first and len(set(choices))==m
        # Keys are kept only for host-side result alignment.
        keys.extend((game,int(raw[2]),n,m,int(a))for a in choices)
        actions.extend((n,int(a))for a in choices)
        p+=m*32;n+=1
    assert p==len(body)
    states=np.zeros((len(inputs),WIDTH),'<i2')
    for i,a in enumerate(inputs):states[i,:len(a)]=a
    return states,np.array(actions,dtype='<i4'),np.array(keys,dtype='<i4')


def prepare(name,steps):
    assert sys.platform=='win32' and name.isalnum() and 0<steps<=19200 and steps%16==0
    source=WORK/'branches';dest=WORK/name
    dest.mkdir()
    meta=dict(source=sha(source/'settings.json'),steps=steps,shape=WIDTH,code=sha(Path(__file__)))
    roots=arms=0;h=sha256();original=sha256();now=perf_counter()
    for i in range(0,steps,16):
        body=(source/(str(i)+'.bin')).read_bytes()
        original.update(sha256(body).digest())
        x,y,key=read(body)
        roots+=len(x);arms+=len(y)
        # Pairing and order against the published CPU feature rows.
        old=np.fromfile(WORK/'imaged'/(str(i)+'.bin'),'<i2').reshape(-1,74)
        assert np.array_equal(key,old[:,:10].copy().view('<i4'))
        with (dest/(str(i)+'.bin')).open('xb')as f:
            for obj in (np.array([len(x),len(y)],'<i4'),x,y,key):
                f.write(obj.tobytes());h.update(obj.tobytes())
        if (i+16)%3200==0:print(i+16,roots,arms,round(perf_counter()-now,2),flush=True)
    meta.update(roots=roots,arms=arms,digest=h.hexdigest(),original=original.hexdigest())
    (dest/'settings.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',newline='\n')
    print(meta)


if __name__=='__main__':prepare(sys.argv[1],int(sys.argv[2]))
