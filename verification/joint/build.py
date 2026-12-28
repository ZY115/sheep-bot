"""Build and verify the joint-tree binaries in a local Windows workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
import plan48

OUT=ROOT/'out'
WORK=OUT/'joint'
FLAGS=['c++','-target','x86_64-windows-gnu','-mcpu=x86_64_v3','-std=c++20','-O3',
       '-fno-sanitize=all','-s','-ffast-math']
DLL='fc973e080bef67e562204fc009f7865b1b7e4d17a415a6b26a53187f255309ab'
BACKEND='79d58650334ba88584083f848aba8afdf578d3118a3fabf7f72b49e4737aa444'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert __debug__ and sys.platform=='win32'
    p=argparse.ArgumentParser()
    p.add_argument('--zig',default='zig')
    p.add_argument('--recheck',action='store_true',help='Rebuild the library in a temporary directory')
    p.add_argument('--training',action='store_true',help='Prepare feature extraction instead of copying the frozen model')
    args=p.parse_args()
    exe=shutil.which(args.zig)
    assert exe and subprocess.check_output([exe,'version'],text=True).strip()=='0.15.2'
    WORK.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        tmp=Path(tmp)
        def build(dest,flags,source,expected=None,again=False):
            if dest.exists() and expected:
                assert sha(dest)==expected, dest
                if not again:return
            path=tmp/dest.name
            subprocess.run([exe,*flags,*source,'-o',str(path)],check=True,cwd=ROOT)
            if expected:
                assert sha(path)==expected, (path.name,sha(path))
            print('verified',dest.name,sha(path))
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True,parents=True)
                with dest.open('xb') as f:f.write(path.read_bytes())
            elif not expected:
                assert sha(path)==sha(dest),dest

        build(WORK/'search.dll',FLAGS,['-shared','verification/joint/tree.cpp'],DLL,args.recheck)
        build(WORK/'native-tests.exe',FLAGS,['-UNDEBUG','verification/joint/test.cpp'])
        subprocess.run([WORK/'native-tests.exe'],check=True)
        if args.training:
            build(WORK/'features.exe',FLAGS,['verification/joint/features.cpp'])
        else:
            path=WORK/'critic/value.bin'
            if not path.exists():
                path.parent.mkdir(exist_ok=True)
                with path.open('xb') as dest:dest.write((HERE/'model/value.bin').read_bytes())
            assert sha(path)==json.loads((HERE/'model/fit.json').read_text())['weights']
        plan48.parameters()
        backend=OUT/'study/route82/observe.exe'
        folder=tmp/'v82'
        plan48.materialize(folder,plan48.sources())
        build(backend,FLAGS,['-I'+str(folder/'solver'),'-I'+str(folder),str(folder/'observe.cpp')],BACKEND)
        info=backend.with_suffix('.json')
        if not info.exists():
            info.write_text(json.dumps(dict(exe=BACKEND,command=FLAGS),indent=2)+'\n',newline='\n')
        build(OUT/'levels.exe',FLAGS[:-3]+['-ffast-math','-Isolver','-fno-sanitize=all','-s'],
              ['verification/tools/levels.cpp'],'aad501d230e5aa66fed7540de92a73082fe1c4b31a0371a0cc4f66ed7c24aba0')


if __name__=='__main__':
    main()
