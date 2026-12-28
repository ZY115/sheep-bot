"""Compare every head of the two ranking implementations on shared inputs."""
from pivots import Rule,rank,digest,Path,json,torch,np,argparse
import subprocess


def check(a):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    x=np.memmap(a.input,dtype='<f2',shape=(a.rows,3,256),mode='c')
    mask=x[:,:,227:230].any(2)
    assert np.all((mask.sum(1)>=2)&mask[:,0])
    net=Rule().eval()
    net.load_state_dict(torch.load(a.model,map_location='cpu',weights_only=True))
    net.to(a.device)
    target=a.model.with_suffix('.bin')
    records=json.loads((a.model.parent/'report.json').read_text())
    assert any(r['sha']==digest(target) for r in records)
    dst=a.output.with_suffix('.raw')
    assert not a.output.exists() and not dst.exists()
    subprocess.run([a.exe,target,a.input,dst,str(a.rows)],check=True)
    native=np.fromfile(dst,'<f4').reshape(a.rows,3,6)
    with torch.no_grad():
        py=torch.cat([rank(net(torch.from_numpy(x[i:i+4096]).to(a.device),
                           torch.from_numpy(mask[i:i+4096]).to(a.device))).cpu()
                     for i in range(0,a.rows,4096)]).numpy()
    error=np.abs(native[mask]-py[mask])
    assert np.max(error)<1.e-4
    for x in (native,py):x[~mask]=-1.e6
    diff=native.argmax(axis=1)!=py.argmax(axis=1)
    order=np.argsort(native,axis=1,kind='stable')!=np.argsort(py,axis=1,kind='stable')
    flips={}
    for t in (.03,.1,.25,.5,1.,2.):
        def choose(v):
            return np.where(v.max(1)>v[:,0]+t,v.argmax(1),0)
        flips[str(t)]=int((choose(native)!=choose(py)).sum())
    result=dict(rows=a.rows,choices=int(mask.sum()),heads=6,changed=int(diff.sum()),changed_order=int(order.any(1).sum()),
         maximum=float(error.max()),mean=float(error.mean()),threshold_flips=flips,
         model=digest(target),executable=digest(a.exe),device=a.device,
         scores=digest(dst))
    print(result)
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--exe',type=Path,default=Path('out/study/check-pivot.exe'))
    p.add_argument('--input',type=Path,default=Path('out/study/pivot-valid/columns'))
    p.add_argument('--rows',type=int,default=290301)
    p.add_argument('--device',default='cuda')
    check(p.parse_args())
