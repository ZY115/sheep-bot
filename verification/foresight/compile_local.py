"""Pin the same C++20 sources and CPU architecture for training and evaluation."""
import argparse
from pathlib import Path
import shutil
import tempfile
from foundation import ROOT,WORK,HERE,FLAGS,plan48,sha,sys,json,subprocess


LIBRARIES=('player','catalog','duel','defer','duelwide','duelwindow','duelrelay',
           'duelplus','swift','prospect','guessface','cloudref','cloudnet')


def build(target,label,zig):
    assert sys.platform=='win32' and __debug__
    exe=shutil.which(zig)
    assert exe and subprocess.check_output([exe,'version'],text=True).strip()=='0.15.2'
    assert (target.isalnum() or target=='map_forks') and label.isalnum()
    src=HERE/(target+'.cpp')
    dest=WORK/(label+('.dll' if target in LIBRARIES else '.exe'))
    assert not dest.exists() and not dest.with_suffix('.json').exists()
    files=plan48.sources()
    sources=[src,*sorted(HERE.glob('*.hpp')),ROOT/'verification/joint/frontier.hpp']
    if target in ('cloudref','cloudnet'):sources.append(HERE/'cloud_cpu.cpp')
    if target=='cloudnet':sources.append(HERE/'catalog.cpp')
    if target=='prospect':sources.append(HERE/'swift.cpp')
    if target in ('duelwide','duelwindow','duelrelay','duelplus'):sources.append(HERE/'duel.cpp')
    if target in ('windowmap','relaymap','relayplus'):sources.append(HERE/'map_forks.cpp')
    if target in ('duelrelay','duelplus','relaymap','relayplus'):sources.append(HERE/'swift.cpp')
    if target=='relayplus':sources.append(HERE/'relaymap.cpp')
    if target=='duelplus':sources.append(HERE/'duelrelay.cpp')
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sources}
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder=ROOT/Path(tmp)
        plan48.materialize(folder,files)
        output=folder/dest.name
        opts=['-shared'] if target in LIBRARIES else []
        cmd=[exe,*FLAGS,*opts,'-I'+str(folder/'solver'),'-I'+str(folder),str(src),'-o',str(output)]
        subprocess.run(cmd,cwd=ROOT,check=True)
        assert all(sha(ROOT/k)==v for k,v in hashes.items())
        with dest.open('xb') as f:f.write(output.read_bytes())
    info=dict(compiler='Zig 0.15.2',flags=FLAGS+opts,plan48=plan48.INPUTS,
              head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              target=target,files=hashes,program=sha(dest))
    dest.with_suffix('.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n',newline='\n')
    print(dest.name,info['program'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('target')
    p.add_argument('label')
    p.add_argument('--zig',default='zig')
    a=p.parse_args()
    build(a.target,a.label,a.zig)
