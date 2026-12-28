"""Export the pinned decision code, six scoring files and Windows demonstration.

Read historical inputs by path and digest. No private recording, platform
configuration, activity history, Python installation or CUDA file is copied.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
from bundle_demo import BASE, S, B, R, load, digest

APP=S+'show_candidate.py'
PLAN=R+'195-selection/'
DECISION=R+'196-design/'
EXE='out/study/route82/observe.exe'


def sources(inputs):
    # Obtain the exact frozen CUDA-free C++ inference headers, including
    # the two homonymous frontier.hpp files at different relative paths.
    files = {name: h for name,h in inputs['files'].items()
             if name.startswith(('solver/', S+'gpu/')) and name.endswith(('.hpp','.h','.inc'))}
    assert all('..' not in name and not Path(name).is_absolute() for name in files)
    request=''.join(inputs['source']+':'+path+'\n' for path in files).encode()
    output=subprocess.check_output(['git','cat-file','--batch'],cwd=BASE,input=request)
    stream=io.BytesIO(output)
    result={}
    for name,checksum in files.items():
        _,kind,size=stream.readline().split()
        assert kind==b'blob'
        raw=stream.read(int(size))
        assert digest(raw)==checksum and stream.read(1)==b'\n'
        result[name]=raw
    assert not stream.read(1)
    return result


def populate():
    lock=load(PLAN+'lock.json')
    info=load(DECISION+'observe.json')
    protocol=load(DECISION+'noise-design.json')
    paths=load(PLAN+'weights.json')
    inputs=load(PLAN+'inputs.json')
    assert protocol['selection']==digest((BASE/PLAN/'lock.json').read_bytes())
    keys=[EXE,'solver/__init__.py',B+'continue_round.py',APP,PLAN+'lock.json',PLAN+'inputs.json',
          PLAN+'weights.json',DECISION+'noise-design.json',DECISION+'observe.json',
          R+'180-reading/checked.csv',R+'183-calibration/checked.csv',R+'211-example/rep82k.csv']
    keys += [S+n+'.py' for n in ('prefix','run','diagnose','record','blind_demo','visibility',
                                 'device','sampling','pixels','decider','build','calibration','rounds')]
    keys += [n+'.py' for n in ('vision','edges','items','slots','player','fakegame','ponder',
                               'tape','world','guide','lifeline')]
    bundle={k:(BASE/k).read_bytes() for k in keys}
    bundle.update(sources(inputs))
    for k,h in lock['models'].items():
        raw=(BASE/paths[k]).read_bytes()
        assert digest(raw)==h==protocol['models'][k]
        bundle[k]=raw
    bundle['source/observe.cpp']=(BASE/'out/study/route82/observe.cpp').read_bytes()
    assert digest(bundle[EXE])==info['exe']==protocol['exe']
    assert digest(bundle['source/observe.cpp'])==info['inputs']['observe.cpp']
    assert digest(bundle[DECISION+'observe.json'])==protocol['build']
    for key,h in protocol['code'].items():
        if key in bundle:assert digest(bundle[key])==h
    for key,raw in bundle.items():
        if key.startswith(S+'gpu/'):
            assert digest(raw)==info['inputs'][Path(key).name]
    def js(k,d):
        bundle[k]=(json.dumps(d,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
    js(B+'round234.json',dict(cards=load(B+'round234.json')['cards']))
    js(B+'positions/new156.json',dict(corrected=load(B+'positions/new156.json')['corrected']))
    bundle['requirements.txt']=b'numpy==2.3.5\nopencv-python-headless==5.1.0.95\nPillow==13.0.0\n'
    bundle['README.txt']=('''羊了个羊 · 固定候选的 Windows 离线复核

解压到一个新目录，在此目录打开 PowerShell。只使用本地模拟器。不连接设备，不读取账号，不修改系统默认设置。几何复核需要 64 位 Windows、支持 x86-64-v3 的 CPU 及 Python 3.11 或更新版本。已用 Python 3.12.14 复核。

一、复现同一局的原版和新版

python -X utf8 -I -B verification/study/show_candidate.py

无需网络、显卡或第三方 Python 库。两个起点分别为开局与已经接收 156 次点击的校正存档。程序为每组单独启动求解进程。基础预算 240，单线程，无时间截断、无道具，动作序列根据已看到的牌逐步生成。每次退出后才核对牌局证书。

预期结果
开局      原版结束在 183，候选完成 234
校正点    原版结束在 189，候选完成 234

可加 --challenge，逐次暂时交换完全看不见的牌的图案并核对公开观察相同。测试后恢复真值，检查的是输入隔离。原始重建牌和校正点来自已公开的匿名开发材料，不能据此估计真机胜率。

二、可选的识图与点击演示

使用 requirements.txt 中列出的图像库和 Windows 的微软雅黑及 Segoe UI Emoji。字体或版本变化可能改变图像识别。以下只调用模拟器在内存中渲染的画面。

python -X utf8 -B verification/study/show_candidate.py --images normal
python -X utf8 -B verification/study/show_candidate.py --images miss --mode 3
python -X utf8 -B verification/study/show_candidate.py --images shift --mode 15
python -X utf8 -B verification/study/show_candidate.py --images late --mode 15

模式 0 使用原取图逻辑，模式 3 调整重复图像与慢速点击的间隔，模式 15 再根据抽样确认动态校准。各模式都要求看到实际反馈。模式 15 仍在研究中。

三、复核来源

评分器来自研究分支的 135dee2。source/observe.cpp 和附带的 C++ 头文件是对应的会话程序源代码。输入使用标准输入和输出，程序自身不操作手机。Windows 编译示例采用 Zig 0.15.2，输出到新文件。

zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -fno-sanitize=all -s -ffast-math -Isolver -Iverification/study source/observe.cpp -o local-observe.exe

完整对照使用的锁定参数在 verification/study/results/195-selection/lock.json。weights.json 记载这些权重在原研究仓库里的位置，压缩包按实际运行路径放置。每个文件的摘要见 SHA256SUMS.txt。
''').encode('utf-8-sig')
    bundle['SHA256SUMS.txt']=''.join(f'{digest(v)}  {k}\n'for k,v in sorted(bundle.items())).encode()
    return bundle


def build(dest,threads,geometry_only):
    assert not dest.exists() and 1<=threads<=4 and sys.platform=='win32'
    bundle=populate()
    raw=io.BytesIO()
    with zipfile.ZipFile(raw,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for k,v in sorted(bundle.items()):
            assert not Path(k).is_absolute() and '..' not in k and '\\' not in k
            assert Path(k).suffix in ('.py','.cpp','.hpp','.h','.inc','.txt','.json','.csv','.bin','.exe')
            item=zipfile.ZipInfo(k, (2026,12,27,0,0,0))
            out.writestr(item,v,compress_type=zipfile.ZIP_DEFLATED)
    dest.parent.mkdir(parents=True,exist_ok=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    with TemporaryDirectory(dir=dest.parent)as tmp:
        with zipfile.ZipFile(raw) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        for k,v in bundle.items():assert (Path(tmp)/k).read_bytes()==v
        params=[sys.executable,'-X','utf8','-B']
        for extra in [[],['--challenge']]:
            subprocess.run(params+['-I',APP]+extra,env=env,cwd=tmp,check=True)
        if not geometry_only:
            trials=[('normal',0),('miss',3),('shift',15),('late',15)]
            def image(task):
                scenario,mode=task
                subprocess.run(params+[APP,'--images',scenario,'--mode',str(mode)],
                               env=env,cwd=tmp,check=True)
            with ThreadPoolExecutor(threads)as pool:
                list(pool.map(image,trials))
    with dest.open('xb')as f:f.write(raw.getvalue())
    print('verified',len(bundle),dest,dest.stat().st_size,digest(dest.read_bytes()))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Verification requires assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--jobs',type=int,default=2)
    cli.add_argument('--geometry-only',action='store_true')
    args=cli.parse_args()
    build(args.dest,args.jobs,args.geometry_only)
