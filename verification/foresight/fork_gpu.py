"""Matched full-horizon CUDA interventions on the private training atlas.

Select states and action slates before simulating any candidate. Input order,
teacher targets, hidden assignments and branch outcomes are stored separately
from actor inputs. Do not carry a hidden assignment across a new observation.
"""
from gpu_judge import *
import subprocess


def candidates(atlas,teacher,camera,ids,seed,tag):
    # root, slot, stock, role, incumbent, alternatives (all physical codes).
    # Priority of top candidates is conditional only on public marks.
    c,x,acts,error=camera.query(atlas,ids)
    t=atlas.targets(ids)
    assert not error.any()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        logits,_=teacher(c,x,acts!=OUT)
    legal=acts!=OUT
    anchor=t[:,7].int()
    assert (((acts==anchor[:,None])&legal).sum(1)==1).all()
    stock=t[:,1];slots=t[:,0]
    item=(anchor<0)|(anchor>=1000)
    late=(stock&1)==0
    empty=c[:,3]==0
    hit=c[:,2]>0
    # The selection stream is separate from the sequence of latent worlds.
    u=torch.rand(len(ids),generator=seed,device=DEV)
    rate=torch.where(empty,.20,.023)+late*.028
    rate+=((slots>=4)&empty)*.15
    rate+=(hit&(slots>=4)&(c[:,3]<=1))*.045
    rate+=(slots==5)*.065
    if tag=='contact':rate=torch.where(empty,rate,rate*.18)
    if tag=='broad':rate=rate+.06
    keep=(legal.sum(1)>1)&(item|(u<rate))&(slots>=3)&(t[:,5]>=36)
    out=ids[keep]
    if not len(out):return None
    t=t[keep];acts=acts[keep];x=x[keep];logits=logits[keep]
    legal=legal[keep];anchor=anchor[keep]
    rank=t[:,21:25].int()
    card=legal&(acts>=0)&(acts<1000)
    vs=legal&(acts!=anchor[:,None])
    sentinel=torch.full_like(anchor,OUT)
    def top(mask,val):
        valid=vs&mask
        k=val.masked_fill(~valid,-1e6).argmax(1)
        return torch.where(valid.any(1),acts.gather(1,k[:,None])[:,0],sentinel)
    def declared(code):
        return torch.where((acts==code[:,None]).any(1),code,sentinel)
    def resource(code):
        return declared(torch.full_like(anchor,code))
    pile=card&(x[:,:,49]>0)
    if tag=='contact':
        b=[resource(-101),resource(-103),resource(-102),top(card,logits),top(pile,logits)]
    else:
        b=[resource(-101),top(card,logits),resource(-103),top(pile,logits),resource(-102)]
    b.extend([declared(rank[:,0]),declared(rank[:,1]),top(legal,logits),
              top(legal,torch.rand(logits.shape,device=DEV,generator=seed)),
              declared(rank[:,2]),top(card&(x[:,:,7]==0),logits)])
    matrix=torch.full((len(out),6),OUT,dtype=torch.int32,device=DEV)
    matrix[:,0]=anchor
    cur=torch.ones(len(out),dtype=torch.long,device=DEV)
    row=torch.arange(len(out),device=DEV)
    for a in b:
        use=(a!=OUT)&(cur<6)&(matrix!=a[:,None]).all(1)
        matrix[row[use],cur[use]]=a[use]
        cur+=use
    assert (cur>=2).all()
    member=(matrix[:,:,None]==acts[:,None,:])&legal[:,None,:]
    assert (member.sum(2)==(matrix!=OUT)).all()
    # Keep metadata only for mapping the outcomes back to the same public state.
    return torch.cat([out[:,None],cur[:,None],matrix],1).int()


def slate(atlas,teacher,cam,args,part):
    seed=torch.Generator(device=DEV).manual_seed(2021451+part*10101)
    frames=atlas.frames
    first=frames[:,0]
    mask=(first>=part*1600)&(first<(part+1)*1600)
    indices=atlas.index[mask]
    rows=[]
    for ids in indices.split(4096):
        block=candidates(atlas,teacher,cam,ids,seed,args.focus)
        if block is not None:rows.append(block)
    table=torch.cat(rows)
    return table


def assign(table,atlas,part,num,style):
    lanes=torch.arange(6,device=DEV)
    include=lanes[None,:]<table[:,1:2]
    root=table[:,0:1].expand(-1,6)[include]
    slot=lanes[None,:].expand(len(table),6)[include].int()
    action=table[:,2:][include]
    ids=root.repeat_interleave(num)
    moves=action.repeat_interleave(num)
    pos=slot.repeat_interleave(num)
    mode=torch.arange(num,device=DEV,dtype=torch.int32).repeat(len(root))
    regime=torch.zeros_like(mode)
    if style!='actual':
        regime[mode>=num//2]=2
        regime[mode==num-1]=3
        if style=='local':regime[mode==num-1]=2
        mixed=(atlas.frames[ids,36] & 65535)!=0
        regime[(mode>0)&mixed]=3
    # Identical root and repetition -> identical exogenous streams.
    code=atlas.frames[ids,0]*811+atlas.frames[ids,1]
    seeds=(code*722107+mode*8724219+5825339).int()
    # Bucket by observed length, never by remaining cards or hidden geometry.
    exposed=(atlas.frames[ids,37] >> 16)
    order=exposed.argsort(stable=True)
    def align(t):return t[order].contiguous()
    return (align(t)for t in (ids,seeds,regime,moves,pos,mode))


def simulate(game,atlas,net,table,args,part):
    start=perf_counter()
    ids,seeds,modes,actions,pos,reps=assign(table,atlas,part,args.trials,args.style)
    out=[];total=0
    for j in range(0,len(ids),args.batch):
        sl=slice(j,j+args.batch)
        result=game.play(atlas,net,ids[sl],seeds[sl],modes[sl],first=actions[sl],chunk=args.chunk)
        assert ((result[:,0]==1)|(result[:,0]==2)).all()
        assert ((result[:,1]==0)==(result[:,0]==1)).all() and (result[:,1]%3==0).all()
        assert (result[:,2]>0).all() and (result[:,4]>=result[:,1]).all()
        total+=int(result[:,2].sum())
        idx=ids[sl]
        info=torch.stack([atlas.frames[idx,0],atlas.frames[idx,1],pos[sl],actions[sl],reps[sl],modes[sl]],1)
        out.append(torch.cat((info,result),1))
        if (j//args.batch+1)%32==0:
            print('part',part,j+len(result),'/',len(ids),'moves',total,round(perf_counter()-start,2),flush=True)
    raw=torch.cat(out).cpu().numpy()
    key=np.lexsort((raw[:,4],raw[:,2],raw[:,1],raw[:,0]))
    records=raw[key]
    assert len(records)==int(table[:,1].sum())*args.trials
    shaped=records.reshape(-1,args.trials,22)
    assert (shaped[:,:,:4]==shaped[:,0:1,:4]).all()
    assert (shaped[:,:,4]==np.arange(args.trials)).all()
    stems=shaped[:,0,2]==0
    assert stems.sum()==len(table)
    head=np.repeat(np.flatnonzero(stems),table[:,1].cpu().numpy())
    assert (shaped[head,:,10]==shaped[:,:,10]).all()
    assert (shaped[head,:,11]==shaped[:,:,11]).all()
    win=shaped[:,:,7]==0
    diff=win.astype('i')-win[head].astype('i')
    print('part',part,'states',len(table),'arms',len(shaped),'trials',len(raw),'moves',total,
          'flips',int((diff>0).sum()),int((diff<0).sum()),round(perf_counter()-start,2),flush=True)
    return records


def run(args):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available()
    assert args.name.isalnum() and args.trials in (2,4,6,8,12,16) and 0<=args.first<args.end<=120
    torch.set_num_threads(1)
    net,meta=restore(args.actor)
    net.requires_grad_(False).eval()
    game=Arena(args.batch);cam=Camera()
    assert meta['camera']==cam.key
    config=dict(actor=args.actor,weights=meta['weights'],camera=cam.key,stepper=sha256(game.source).hexdigest(),
                code=sha(Path(__file__)),loader=sha(HERE/'course_cuda.py'),game=sha(HERE/'gpu_judge.py'),
                src=args.src,trials=args.trials,focus=args.focus,style=args.style,chunk=args.chunk,batch=args.batch,
                device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    dest=WORK/args.name;dest.mkdir(exist_ok=True)
    setup=dest/'settings.json'
    if setup.exists():assert config==json.loads(setup.read_text())
    else:setup.write_text(json.dumps(config,sort_keys=True,indent=2)+'\n',newline='\n')
    print('cuda',config['device'],'policy',args.actor,flush=True)
    for part in range(args.first,args.end):
        outfile=dest/f'{part}.npy'
        report=dest/f'{part}.json'
        assert not outfile.exists() and not report.exists()
        atlas=Atlas(args.src,part,part+1)
        first=perf_counter()
        table=slate(atlas,net,cam,args,part)
        result=simulate(game,atlas,net,table,args,part)
        with outfile.open('xb')as out:np.save(out,result,allow_pickle=False)
        rec=dict(pack=part,input=atlas.digest,states=len(table),arms=len(result)//args.trials,
                 trials=len(result),decisions=int(result[:,8].sum()),digest=sha(outfile),
                 head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                 seconds=perf_counter()-first)
        report.write_text(json.dumps(rec,sort_keys=True,indent=2)+'\n',newline='\n')
        del atlas,result,table


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('first',type=int)
    p.add_argument('end',type=int)
    p.add_argument('--actor',default='swiftLong')
    p.add_argument('--src',default='walks')
    p.add_argument('--trials',type=int,default=4)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--chunk',type=int,default=16)
    p.add_argument('--focus',choices=('contact','standard','broad'),default='contact')
    p.add_argument('--style',choices=('actual','local','mixed'),default='mixed')
    run(p.parse_args())
