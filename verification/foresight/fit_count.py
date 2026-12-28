"""Train a run-length table on the growth corpus. Discard all labels at deployment."""
from foundation import JOBS,HERE,sys
sys.path.insert(0,str(HERE))
from course import group,PER,SHARDS,WORK,sha,sha256,Path,json,np,subprocess,argparse
from pile_count import length
from concurrent.futures import ProcessPoolExecutor


def chunk(key):
    src,part,stride=key
    base=PER*part
    d,f=group(src,base,base+PER)
    use=f[::stride]
    h=sha256(d.tobytes()+use.tobytes()).hexdigest()
    marked=np.unpackbits(use[:,24:35].copy().view('u1'),axis=1,bitorder='little')
    taken=np.unpackbits(use[:,2:13].copy().view('u1'),axis=1,bitorder='little')
    total=np.zeros((2,17,8),dtype=np.int64)
    cells=d[:,4:356]
    coords=[[(a&127,(a>>7)&127)for a in row]for row in cells.tolist()]
    depths=((cells>>22)&15)-1
    rows,cols=np.nonzero(marked&(depths[use[:,0]-base]>0))
    previous=-1;seen=None
    for r,j in zip(rows.tolist(),cols.tolist()):
        idx=int(use[r,0])-base
        if r!=previous:
            known=np.flatnonzero(taken[r])
            assert len(known)==int(use[r,37]>>16)
            seen={coords[idx][u]for u in known.tolist()}
            previous=r
        x,y=coords[idx][j]
        label=int(depths[idx,j])
        total[int(idx%20==19),length(seen,x,y),label]+=1
    return total,h


def run(a):
    assert __debug__ and sys.platform=='win32'
    assert a.name.isalnum() and a.src.isalnum() and 0<a.count<=SHARDS and a.stride>=1
    dst=WORK/a.name;dst.mkdir()
    hashes=[];data=np.zeros((2,17,8),dtype=np.int64)
    with ProcessPoolExecutor(JOBS)as workers:
        for obs,h in workers.map(chunk,[(a.src,i,a.stride)for i in range(a.count)]):
            data+=obs;hashes.append(h)
    train,held=data
    # Sparse rows back off to the closest shorter observed run.
    stable=train.copy()
    for i in range(1,17):
        if stable[i].sum()<100:stable[i]=stable[i-1]
    assert (stable.sum(1)>0).all()
    p=stable/stable.sum(1,keepdims=True)
    estimates=dict(median=(p.cumsum(1)>=.5).argmax(1),mode=p.argmax(1),
                   mean=np.rint(p@np.arange(8)).astype('i'),
                   constant=np.full(17,train.sum(0).argmax()))
    metrics={}
    for k,v in dict(observed=np.ones(17,dtype='i'),**estimates).items():
        dist=np.abs(v[:,None]-np.arange(8)[None,:])
        metrics[k]=dict(exact=float((held*(dist==0)).sum()/held.sum()),
                        mae=float((held*dist).sum()/held.sum()))
        print(k,v.tolist(),metrics[k],flush=True)
    meta=dict(args=vars(a),estimates={k:v.tolist()for k,v in estimates.items()},validation=metrics,
              counts=data.tolist(),source=sha(WORK/a.src/'settings.json'),parts=hashes,
              projection=sha(HERE/'pile_count.py'),code=sha(Path(__file__)),
              head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (dst/'fit.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',newline='\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--src',default='walks')
    p.add_argument('--count',type=int,default=16)
    p.add_argument('--stride',type=int,default=13)
    run(p.parse_args())
