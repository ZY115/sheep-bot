"""Export a small offline pixel replay, verify the extracted files, then publish locally."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
from bundle_demo import BASE,S,R,B,load,digest

P=R+'102-bursts/'
POLICY='safe7q'


def export(exe,dest,check_all):
    info=load(P+'pixel.json')
    metadata=info['arm'][POLICY]
    refs=load(P+'coefficients.json')
    models={}
    targets=['solver/net.bin','solver/blind.bin','solver/__init__.py',B+'continue_round.py']
    targets.extend(n+'.py' for n in ('vision','edges','items','slots','player','fakegame','ponder','tape','world','guide','lifeline'))
    targets.extend(S+n+'.py' for n in ('run','rounds','prefix','device','pixels','visibility','decider','build'))
    bundle={k:(BASE/k).read_bytes() for k in targets}
    for k,h in metadata['weights'].items():
        src=metadata['cfg'][k]
        ref=refs[src]
        name=R+ref['file']
        assert '..' not in name and name.endswith('.bin')
        bundle[name]=(BASE/name).read_bytes()
        assert digest(bundle[name])==h==ref['sha256']
        models[src]=ref
    def js(k,value):
        bundle[k]=(json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode()
    js(B+'round234.json',dict(cards=load(B+'round234.json')['cards']))
    js(P+'pixel.json',dict(arm={POLICY:metadata}))
    js(P+'coefficients.json',models)
    bundle['observe.exe']=exe.read_bytes()
    build=json.loads(exe.with_suffix('.json').read_text())
    assert build['platform']=='win32' and build['exe']==info['exe']==digest(bundle['observe.exe'])
    js('build.json',build)
    ver=info['versions']
    bundle['requirements.txt']=('numpy=='+ver['numpy']+'\nopencv-python-headless=='+ver['cv2']
                                 +'.95\nPillow=='+ver['pillow']+'\n').encode()
    bundle['README.txt']=('''Windows 离线识图复核

使用支持 x86-64-v3 的 Windows 电脑和微软雅黑字体。解压到新目录，打开 PowerShell。已在 Python 3.12.14 上复核。所用 NumPy、Pillow 和 OpenCV 版本列在 requirements.txt。无需显卡或手机。

python -B verification/study/pixels.py observe.exe demo safe7q --archived --area 1

程序只在本地内存中渲染历史重建牌。不会连接手机、读取游戏账号或操作鼠标。输出为 demo/safe7q.json。每次换一个新目录名。

在本次相同版本和字体下，预期 result 为 won，accepted 为 234，remaining 和 bar 均为 0，requests 为 153。最后几张牌有两次调用原搜索。最终路径由控制器边观察边生成，裁判在它执行完后核对点击、遮挡和手牌规则。

下面两种运行条件分别复核随机漏点和画面偏移。

python -B verification/study/pixels.py observe.exe missed safe7q --archived --area 1 --drop 0.03
python -B verification/study/pixels.py observe.exe shifted safe7q --archived --area 1 --left 58.2

这是同一副开发用历史重建牌。画面由程序生成。真实手机端和不同版本的视觉识别效果有待独立验证。压缩包来自本机离线研究分支，源代码见 verification/study。
''').encode('utf-8-sig')
    bundle['SHA256SUMS.txt']=''.join(f'{digest(v)}  {k}\n' for k,v in sorted(bundle.items())).encode()
    assert not dest.exists()
    dest.parent.mkdir(exist_ok=True,parents=True)
    pool=io.BytesIO()
    with zipfile.ZipFile(pool,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(bundle.items()):
            assert '..' not in k and not Path(k).is_absolute()
            z.writestr(k,v)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        with zipfile.ZipFile(pool) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        for k,v in bundle.items():assert (Path(tmp)/k).read_bytes()==v
        references={r['name']:r for r in csv.DictReader((BASE/P/'checked.csv').read_text().splitlines())}
        env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
        cases=[('pixel73b','demo',[])]
        if check_all:
            cases.extend([('pixel73drop','missed',['--drop','0.03']),
                          ('pixel73offset','shifted',['--left','58.2'])])
        for source,out,extra in cases:
            cmd=[sys.executable,'-B',S+'pixels.py','observe.exe',out,POLICY,'--archived','--area','1',*extra]
            subprocess.run(cmd,cwd=tmp,env=env,check=True)
            data=json.loads((Path(tmp)/out/(POLICY+'.json')).read_text(encoding='utf8'))
            ref=references[source+'/'+POLICY]
            for k in ('steps','result','path','accepted','requests','bar','remaining','clicks','misses','searches'):
                assert str(data[k])==ref[k],(k,data[k],ref[k])
            assert data['result']=='won' and data['accepted']==234
    with dest.open('xb')as f:f.write(pool.getvalue())
    print('verified',dest,dest.stat().st_size,digest(dest.read_bytes()))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable verification')
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--check-all',action='store_true')
    a=p.parse_args()
    export(a.exe,a.output,a.check_all)
