"""Inject optional geometry hints only into a temporary copy of the pinned Plan48 files."""
import argparse
from pathlib import Path
import json
import subprocess
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiments import ROOT, HERE, WORK, FLAGS, plan48, digest


def build(zig,label):
    assert __debug__ and sys.platform=='win32' and label.isalnum()
    assert subprocess.check_output([zig,'version'],text=True).strip()=='0.15.2'
    files = plan48.sources()
    def edit(path,old,new):
        data = files[path].decode('utf8')
        assert data.count(old)==1,old
        files[path] = data.replace(old,new).encode()
    sky = 'gpu/skyline.hpp'
    edit(sky,'#include "district.h"','#include "district.h"\n#include "maphint.hpp"')
    edit(sky,'struct Skyline {','struct Skyline {\n  prior::Memory geometry;')
    edit(sky,'    int peak=0,components=0,seenPiles=0,known=0;',
         '    geometry.read(v,place,depth,n,m);\n    int peak=0,components=0,seenPiles=0,known=0;')
    edit(sky,'v.pile[i]+1:std::max(1,roof-local+1);',
         'v.pile[i]+1:geometry.height(i,std::max(1,roof-local+1));')
    edit(sky,'      int h=height[i],freed=0,hidden=0;',
         '      geometry.augment(i,a);\n      int h=height[i],freed=0,hidden=0;')
    edit('gpu/flow.hpp','    std::vector<int> order(legal.size());',
         '    graph.geometry.promote(legal,first,q.slot);\n    std::vector<int> order(legal.size());')
    files['gpu/maphint.hpp'] = (HERE/'maphint.hpp').read_bytes()
    dest = WORK/(label+'.exe')
    assert not dest.exists()
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        plan48.materialize(folder,files)
        exe = folder/dest.name
        subprocess.run([zig,*FLAGS,'-I'+str(folder/'solver'),'-I'+str(folder),
                        str(folder/'observe.cpp'),'-o',str(exe)],check=True,cwd=ROOT)
        dest.write_bytes(exe.read_bytes())
    info = dict(compiler='Zig 0.15.2',flags=FLAGS,source=digest(HERE/'maphint.hpp'),
                injector=digest(Path(__file__)),base=plan48.INPUTS,program=digest(dest),
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    dest.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n',newline='\n')
    print(dest.name,info['program'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--zig',required=True)
    args = p.parse_args()
    build(args.zig,args.label)
