"""按完整真值搜索无道具证据，不参与在线求解。失败只记为未证实。"""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
from prove import get, solve

ROUNDS = [
    ('beam',24,0),
    ('extended',128,1),
    ('deep',512,3),
    ('focus',1050,2),
    ('broad',2048,7)
]


def prove_all(levels, prior, jobs):
    solve('hold',sorted(prior),40,600,jobs,levels)
    initial=get(Path('proof.hold.csv'))
    ids = [k for k,r in initial.items() if r['status']!='path' and prior[k]['win']=='0']
    for tag, width, variant in ROUNDS:
        if not ids:
            break
        source=Path(tag+'.ids')
        source.write_text(''.join(f'{i}\n' for i in sorted(ids)))
        out=Path(tag+'.csv')
        subprocess.run(['./oracle_beam',str(levels),str(source),str(out),str(width),str(jobs),str(variant)],check=True)
        check=get(out)
        assert set(check)==set(ids)
        ids=[k for k,r in check.items() if r['status']!='path']
        print(tag,'未证实',len(ids),flush=True)


def pack(directory, output):
    paths={}
    for name in ['proof.hold']+[r[0] for r in ROUNDS]:
        for k, r in get(directory/(name+'.csv')).items():
            if r['status']=='path':
                order=list(map(int,r['path'].split()))
                assert len(order)==int(r['n']) and k not in paths
                paths[k]=order
        print(name,len(paths),flush=True)
    text=json.dumps(paths,separators=(',',':'),sort_keys=True)
    output.write_bytes(gzip.compress(text.encode(),mtime=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--levels',type=Path,default=Path('hold'))
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--pack-only',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('paths.json.gz'))
    args=parser.parse_args()
    if not args.pack_only:
        prove_all(args.levels,get(Path('current.hold.csv')),args.jobs)
    pack(Path.cwd(),args.output)

