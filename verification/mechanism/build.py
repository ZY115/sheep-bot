"""Build the standalone offline proof tools with the pinned Windows toolchain."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from evidence import ROOT, HERE, WORK, digest

FLAGS = ['c++','-target','x86_64-windows-gnu','-mcpu=x86_64_v3','-std=c++20','-O3',
         '-fno-sanitize=all','-s','-ffast-math','-Wl,--stack,16777216']


def build(name,zig,label):
    assert sys.platform=='win32' and __debug__ and name.isalnum() and label.isalnum()
    assert subprocess.check_output([zig,'version'],text=True).strip()=='0.15.2'
    WORK.mkdir(exist_ok=True,parents=True)
    src = HERE/(name+'.cpp')
    out = WORK/(label+'.exe')
    checksum = digest(src)
    assert not out.exists()
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        dest = Path(d)/out.name
        subprocess.run([zig,*FLAGS,str(src),'-o',str(dest)],check=True,cwd=ROOT)
        assert checksum==digest(src)
        out.write_bytes(dest.read_bytes())
    info = dict(compiler='Zig 0.15.2',flags=FLAGS,source=src.name,sha256=checksum,exe=digest(out),
                head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    out.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8',newline='\n')
    print(out.name,info['exe'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('label')
    p.add_argument('--zig',required=True)
    a = p.parse_args()
    build(a.name,a.zig,a.label)
