"""Build an optional session-mode decision binary without modifying the game client.

With no STUDY_AGENT specified, use the existing decision procedure. In replay
mode, set the environment only on the child process. No app or device access.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from build import ROOT, HERE, SOLVER, TARGET, edit, sha


def build(out, zig):
    out.mkdir(exist_ok=True,parents=True)
    source=out/'observe.cpp'
    shutil.copyfile(SOLVER/'decide.cpp',source)
    edit(source,'using namespace sheep;', '''#include "gpu/observed.hpp"
using namespace sheep;
namespace {
std::unique_ptr<lane::PolicyInput> observed;
lane::Trail publicTrail;
}''')
    edit(source,'  auto net = std::make_unique<Networks>();','''  auto net = std::make_unique<Networks>();
  if(const char* file=std::getenv("STUDY_AGENT");file&&*file){
    observed=std::make_unique<lane::PolicyInput>();
    try{observed->load();}
    catch(const std::exception& e){std::cerr<<e.what()<<"\\n";return 2;}
  }''')
    edit(source,'''  bud.hard = HARD; Muse muse(v, bud.seed, bud.threads, &mind, law);
  Plan a = think([&](const Law& now) { return muse(std::max(1, guesses), now); }, types, net, bud, law);
  if(bud.blindMode && !bud.afterItem)protectKnown(v,a);''','''  bud.hard = HARD;
  Plan a;
  if(observed && observed->flow.choose(v,types,bud,a,*observed,&publicTrail)){
    mind.clear();
  }else{
    Muse muse(v, bud.seed, bud.threads, &mind, law);
    a = think([&](const Law& now) { return muse(std::max(1, guesses), now); }, types, net, bud, law);
    if(bud.blindMode && !bud.afterItem)protectKnown(v,a);
  }''')
    windows=os.name=='nt'
    exe=out/('observe.exe' if windows else 'observe')
    cmd=[zig,'c++',*TARGET] if zig else ['clang++','-O3','-std=c++20','-march=native']
    cmd+=['-ffast-math','-I'+str(SOLVER),'-I'+str(HERE),str(source),'-o',str(exe)]
    subprocess.run(cmd,check=True)
    records=[source,HERE/'decider.py',SOLVER/'decide.cpp',*SOLVER.glob('*.hpp'),
             *SOLVER.glob('*.inc'),*(HERE/'gpu').glob('*.h*')]
    info=dict(platform=sys.platform,command=cmd[1:-4],exe=sha(exe),
              inputs={p.name:sha(p) for p in records})
    info['command']=[s for s in info['command'] if not s.startswith('-I')]
    exe.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(exe.name,info['exe'])


def parameters(arm):
    from rounds import ARMS
    source=ARMS[arm]
    if source and (source.get('QUICK')!=600 or source.get('PROJECT')!=3 or
                   source.get('GUARD')!=0 or source.get('FREE')!=1):
        raise ValueError('Only stock and direct public policies are supported')
    return {'STUDY_'+k:str(v) for k,v in source.items() if k!='GUARD'}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--zig')
    a=p.parse_args()
    build(a.out,a.zig)
