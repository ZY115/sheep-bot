"""Feed independently generated assignment families to the existing blind PPO loop."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import training_set as pack
from open_policy import train, settings
from aperture import DEV,Field,torch
import numpy as np


def configure_actions():
    # Scope the extended launch dimensions to the isolated structural training process.
    # The network pools variable numbers of legal moves. An observation can fit 128
    # cards including spares and at most 3 inventory actions, padded up to 132.
    import aperture
    import prospect_cuda
    assert aperture.A==prospect_cuda.A==64
    base = aperture.program
    def expanded(*args):
        code = base(*args)
        assert code.count(b'Actions=64,')==1
        return code.replace(b'Actions=64,',b'Actions=132,')
    aperture.A = prospect_cuda.A = 132
    aperture.program = expanded


def feed(src,first,end):
    assert src=='structural' and 0<=first<end<=pack.SHARDS
    meta = []
    for k in range(first,end):
        tag = pack.check(k)
        meta.append(tag)
    rows = np.concatenate([np.fromfile(pack.path(k),'<i4').reshape(pack.PER,444) for k in range(first,end)])
    assert np.array_equal(rows[:,0],np.arange(first*pack.PER,end*pack.PER))
    assert np.all(rows[:,2:4]==0) and np.all(rows[:,356:]==0)
    initial = np.zeros((len(rows),56),dtype='<i4')
    initial[:,0] = rows[:,0]
    core = initial[:,35:50].view('<i2')
    core[:,1] = 7
    core[:,3:5] = -1
    core[:,6] = 15
    core[:,7:9] = -999
    core[:,9:21] = -1
    labels = [g for t in meta for g,_ in t['rows']]
    return SimpleNamespace(decks=torch.tensor(rows,device=DEV),frames=torch.tensor(initial,device=DEV),
                           groups=np.array(labels),data=[(v['id'],v['sha256']) for v in meta],
                           start=first*pack.PER)


def audit():
    # Independent Python observer vs. both CUDA aperture settings. Compare physical masks
    # before exposing the observation, and verify the hidden targets were not populated.
    pool = feed('structural',0,1)
    raw = pool.decks.cpu().numpy()
    from verification.study.visibility import mask
    labels = set()
    for mode,cutoff in [('default',38),('strict',20)]:
        sim = Field(256,True,mode,False)
        sim.prepare(pool,7)
        public = pool.frames.cpu().numpy()
        for i,deck in enumerate(raw):
            cells = deck[4:4+deck[1]].astype(np.uint32)
            cards = [(u&127,(u>>7)&127,(u>>14)&255,(u>>26)&31) for u in map(int,cells)]
            assert min(t[3] for t in cards)==0 and max(t[3] for t in cards)==14
            assert all(sum(v[3]==k for v in cards)%3==0 for k in range(15))
            if i>=128:continue
            labels.add(str(pool.groups[i]))
            b = pack.paired.Board(cards,0)
            assert [((int(u)>>22)&15)-1 for u in cells]==b.thickness
            for j,(x,y,z,t) in enumerate(cards):
                visible = 0
                for u,v,w,_ in cards:
                    if w>z:visible |= mask(x,y,u,v)
                def on(offset):
                    return bool(int(public[i,offset+j//32])&(1<<(j%32)))
                assert on(13)==(visible.bit_count()<=cutoff) and on(24)==(not visible)
        assert set(labels)==set(pack.TYPES)
        assert (public[:,35:50].view('<i2')[:,7:9]==-999).all()
        print('aperture',mode,len(raw),'verified',flush=True)


def main():
    configure_actions()
    p = settings()
    p.set_defaults(src='structural')
    p.add_argument('--audit',action='store_true')
    a = p.parse_args()
    if a.audit:
        audit()
        return
    assert a.src=='structural' and a.begin+a.blocks*a.span<=pack.SHARDS
    labels = [pack.digest(pack.path(i).with_suffix('.json'))
              for i in range(a.begin,a.begin+a.blocks*a.span)]
    train(a,feed,{'action_slots':132,'opener':pack.digest(Path(__file__)),'records':labels,
                  'maker':pack.digest(Path(pack.__file__))})


if __name__=='__main__':
    main()
