"""Compile a standalone public-information library. No production source is changed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from build import ROOT,HERE,WORK,FLAGS,digest


def build(name,label,zig):
    assert sys.platform=='win32' and __debug__ and name.isalnum() and label.isalnum()
    assert subprocess.check_output([zig,'version'],text=True).strip()=='0.15.2'
    path=WORK/(label+'.dll')
    assert not path.exists()
    flags=[x for x in FLAGS if x not in ('-ffast-math','-Wl,--stack,16777216')]+['-shared']
    src=HERE/(name+'.cpp')
    inputs={src.name:digest(src),'library.py':digest(Path(__file__))}
    with TemporaryDirectory(dir=WORK) as d:
        out=Path(d)/path.name
        subprocess.run([zig,*flags,str(src),'-o',str(out)],check=True,cwd=ROOT)
        assert digest(src)==inputs[src.name]
        path.write_bytes(out.read_bytes())
    meta=dict(compiler='Zig 0.15.2',flags=flags,inputs=inputs,program=digest(path),
              head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n',newline='\n')
    print(meta)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('name')
    p.add_argument('--zig',required=True)
    a=p.parse_args()
    build(a.source,a.name,a.zig)
