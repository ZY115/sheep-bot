"""Adapter for the small-distribution benchmark only.

Keep the ordinary small-game policy on the stock branch. The public actor
usually requires at least twelve *different* kinds. Set only its entry flag
to ask what it would choose in a four- or five-kind game. Never fall back.
"""
from build import edit,TARGET,SOLVER,HERE,sha
import argparse
from pathlib import Path
import json
import subprocess


def build(src,out,zig):
    source=src/'observe.cpp'
    cfg=json.loads((src/'observe.json').read_text())
    assert cfg['inputs'][source.name]==sha(source)
    assert cfg['inputs']['decide.cpp']==sha(SOLVER/'decide.cpp')
    files=[*SOLVER.glob('*.hpp'),*SOLVER.glob('*.inc'),*(HERE/'gpu').glob('*.h*')]
    # route78 used basenames. Include both distinct frontier.hpp files here.
    for name,h in {f.name:sha(f)for f in files}.items():assert cfg['inputs'][name]==h,name
    headers={f.relative_to(HERE.parents[1]).as_posix():sha(f)for f in files}
    out.mkdir(exist_ok=False)
    code=out/'small.cpp'
    code.write_bytes(source.read_bytes())
    edit(code,'if(observed && observed->flow.choose(v,types,bud,a,*observed,&publicTrail)){',
         '''if(observed){
    if(types>5||v.hidden!=0||bud.most!=1||!v.out.empty()&&
       std::any_of(v.out.begin(),v.out.end(),[](auto x){return x!=0;}))
        throw std::runtime_error("not a small game");
    bud.blindMode=true;
    if(!observed->flow.choose(v,types,bud,a,*observed,&publicTrail))
        throw std::runtime_error("unexpected small-game rejection");''')
    exe=out/'small.exe'
    flags=[*TARGET,'-ffast-math']
    subprocess.run([zig,'c++',*flags,'-I'+str(SOLVER),'-I'+str(HERE),str(code),'-o',str(exe)],check=True)
    m=dict(route=sha(src/'observe.json'),adapter=sha(__file__),code=sha(code),exe=sha(exe),
           flags=flags,compiler=subprocess.check_output([zig,'version']).decode().strip())
    (out/'small.json').write_text(json.dumps(dict(m,headers=headers),indent=2)+'\n')
    print(m,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--zig',required=True)
    a=p.parse_args()
    build(a.source,a.out,a.zig)
