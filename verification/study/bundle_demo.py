"""Package the Windows replay for local review and test it in a clean directory."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

BASE=Path(__file__).resolve().parents[2]
S='verification/study/'
R=S+'results/'
D=R+'93-solution/'
B='verification/blind/'


def load(path):
    return json.loads((BASE/path).read_text(encoding='utf8'))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def minimal(a):
    meta=load(D+'rep69a.json')
    params=meta['params']['savepay50v1']
    refs=load(D+'coefficients.json')
    bundle={k:(BASE/k).read_bytes() for k in [
        'solver/net.bin','solver/blind.bin','solver/__init__.py',B+'continue_round.py',D+'rep69b.csv',
        *[S+n+'.py' for n in ('blind_demo','prefix','diagnose','record','rounds','run')]]}
    models={}
    for key,value in params['checksums'].items():
        src=params['cfg'][key]
        ref=refs[src]
        path=R+ref['file']
        assert '..' not in path and path.endswith('.bin')
        bundle[path]=(BASE/path).read_bytes()
        assert digest(bundle[path])==ref['sha256']==value
        models[src]=ref
    def js(k,d):
        bundle[k]=(json.dumps(d,indent=2,ensure_ascii=False)+'\n').encode('utf8')
    js(D+'coefficients.json',models)
    js(D+'rep69a.json',dict(params=dict(savepay50v1=params)))
    # This is the anonymous development fixture, not the separate holdout.
    # The simulator needs geometry and faces, never a saved winning order.
    js(B+'round234.json',dict(cards=load(B+'round234.json')['cards']))
    js(B+'positions/new156.json',dict(corrected=load(B+'positions/new156.json')['corrected']))
    bundle['observe.exe']=a.exe.read_bytes()
    identity=digest(bundle['observe.exe'])
    info=json.loads(a.exe.with_suffix('.json').read_text())
    assert identity==info['exe'] and info['platform']=='win32'
    js('build.json',info)
    bundle['README.txt']=('''羊了个羊盲打算法的 Windows 离线复核

将整个压缩包解压到空文件夹，在该目录打开 PowerShell。使用 Python 3.11 或更新版本，不需要 GPU、网络或额外的 Python 库。需要支持 x86-64-v3 指令集的 64 位 Windows。

python -I -B verification/study/blind_demo.py observe.exe --strict --orient 3 --hide-partial

加上 --challenge 会另外打乱图案编号、替换当前不可见的图案、旋转和镜像。校验从零步出发。
预期 steps 234、win 1、search 0。标准设置应显示 Matches archived path True。

这是历史开发局的几何重建。程序在每次点击后重新观察。判断过程只收到当前公开画面。完整的匿名牌面只用于生成这些画面与最后的逐步判定。复核路径的摘要在策略进程退出后才比较。

这不是手机实测或独立胜率。程序不会启动游戏、连接设备或操作鼠标。没有修改正在使用的客户端。仅用于本地复核。

构建记录在 build.json。各文件的 SHA-256 在 SHA256SUMS.txt。源代码在同一项目的 verification/study 目录。
''').encode('utf-8-sig')
    bundle['SHA256SUMS.txt']=''.join(f'{digest(v)}  {k}\n' for k,v in sorted(bundle.items())).encode()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    content=io.BytesIO()
    with zipfile.ZipFile(content,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,data in sorted(bundle.items()):
            assert '..' not in k and not Path(k).is_absolute()
            z.writestr(k,data)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        with zipfile.ZipFile(content) as z:
            assert not z.testzip()
            z.extractall(tmp)
        for name,data in bundle.items():assert (Path(tmp)/name).read_bytes()==data
        clean={k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','STUDY_'))}
        cmd=[sys.executable,'-I','-B',S+'blind_demo.py','observe.exe','--orient','3','--hide-partial',
             '--strict','--challenge','--csv','verification.csv']
        subprocess.run(cmd,cwd=tmp,env=clean,check=True)
        import csv
        with (Path(tmp)/'verification.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==21 and all(r['win']=='1' and r['steps']=='234' and r['searches']=='0' for r in rows)
        assert len(set(r['path'] for r in rows))==1
        assert rows[0]['path']==next(r['path'] for r in csv.DictReader((BASE/D/'rep69b.csv').read_text().splitlines())
            if r['offset']=='0' and r['threshold']=='0.4')
    with a.out.open('xb') as target:target.write(content.getvalue())
    print('verified',a.out,a.out.stat().st_size,digest(a.out.read_bytes()))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable verification')
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('out',type=Path)
    minimal(p.parse_args())
