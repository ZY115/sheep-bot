"""Write checked synthetic records only. Reject unexpected columns and metadata."""
import gzip
import json
import re

from joint_data import WORK,HERE,sha
from agent import MODEL
from arena import MANIFEST

COMMIT='6f1e246'
LIBRARY='fc973e080bef67e562204fc009f7865b1b7e4d17a415a6b26a53187f255309ab'
ARMS={'last':'old','joint':'broad','proxy':'carry'}


def pack():
    assert __debug__
    dest=HERE/'results'
    dest.mkdir(exist_ok=True)
    files={}
    def save(name,data):
        path=dest/name
        if path.exists():
            assert path.read_bytes()==data,name
        else:
            with path.open('xb') as f:f.write(data)
        files[name]=sha(path)

    def checked_csv(path,fields):
        raw=path.read_bytes()
        text=raw.decode('ascii')
        assert text.splitlines()[0].split(',')==fields.split()
        assert re.fullmatch(r'[-a-zA-Z0-9_,. \r\n]+',text)
        return raw

    for prefix in ['train','dev','check']:
        file=WORK/prefix/'manifest.csv'
        if prefix in MANIFEST:assert sha(file)==MANIFEST[prefix]
        save(prefix+'.csv.gz',gzip.compress(checked_csv(file,'case group seed n sha256'),mtime=0))

    meta=None
    arms=[]
    comparisons=[]
    for suffix in ['A','R']:
        for prefix,mode in ARMS.items():
            arm=prefix+suffix
            folder=WORK/arm
            blob=(folder/'meta.json').read_bytes()
            d=json.loads(blob)
            assert d['head'].startswith(COMMIT)
            assert d['files']['out/joint/search.dll']==LIBRARY and d['files']['out/joint/critic/value.bin']==MODEL
            assert d['args']['mode']==mode and d['args']['revival']==(suffix=='R')
            assert d['args']['name']==arm
            assert not re.search(r'Users[/\\]|https?:|github_pat_|wxid_|ghp_|[/\\]home[/\\]|token=',blob.decode(),re.I)
            current={k:v for k,v in d.items() if k!='args'}
            if meta is None:meta=current
            assert meta==current
            raw=checked_csv(folder/'games.csv',
                'case group n win left first steps requests order dry early changed edits roots both nodes deep path')
            assert len(raw.splitlines())==1601
            save(arm+'.csv.gz',gzip.compress(raw,mtime=0))
            save(arm+'.json',blob)
            arms.append(arm)
        comparisons.extend([['last'+suffix,'joint'+suffix],['proxy'+suffix,'joint'+suffix],
                            ['last'+suffix,'proxy'+suffix]])
    raw=checked_csv(WORK/'divergence.csv',
        'set case step bar stock bright base joint before after score new_score nodes both depth delta view')
    save('divergence.csv',raw)
    index=dict(files=files,commit=meta['head'],arms=arms,comparisons=comparisons,library=LIBRARY,
               value=MODEL,backend=meta['backend'])
    save('index.json',(json.dumps(index,indent=2,sort_keys=True)+'\n').encode())
    print(len(files),'archives',files['index.json'])

    # Preserve the original index byte for byte. These controls were requested
    # after the outcomes of the frozen three-arm experiment were known.
    original=files['index.json']
    files={}
    extra=['bare']+['stock'+m for m in ('MUS','M','MS','MU','US','S','U')]
    for name in extra:
        folder=WORK/name
        blob=(folder/'meta.json').read_bytes()
        d=json.loads(blob)
        assert d['supplementary'] is True and d['parent']==d['head']==meta['head']
        assert d['args']['name']==name and not d['args']['revival']
        assert d['args']['mode']==('bare' if name=='bare' else 'carry')
        assert d['args'].get('stock','')==('' if name=='bare' else name.removeprefix('stock'))
        added='verification/joint/'+('bare' if name=='bare' else 'subsets')+'.py'
        assert d['files']=={**meta['files'],added:sha(HERE/added.split('/')[-1])}
        assert all(d[k]==v for k,v in meta.items() if k!='files')
        assert not re.search(r'Users[/\\]|https?:|github_pat_|wxid_|ghp_|[/\\]home[/\\]|token=',blob.decode(),re.I)
        fields='case group n win left steps requests roots nodes path'
        raw=checked_csv(folder/'games.csv',fields if name=='bare' else fields+' order')
        assert len(raw.splitlines())==1601
        save(name+'.csv.gz',gzip.compress(raw,mtime=0))
        save(name+'.json',blob)
    extra_index=dict(original=original,files=files,arms=extra,supplementary=True)
    save('supplement.json',(json.dumps(extra_index,indent=2,sort_keys=True)+'\n').encode())
    print(len(files),'supplement files',files['supplement.json'])


if __name__=='__main__':
    pack()
