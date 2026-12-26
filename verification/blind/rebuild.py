"""离线重建盲打基准。默认只展开并校验合成牌，其他动作均需显式选择。"""
from __future__ import annotations
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'verification/pre-prediction/solver'
RESULTS = HERE/'results'
TRAIN = HERE/'training'
DATA = ROOT/'benchmark/boards.v1.dat'
FLAGS = ('-O3', '-ffast-math', '-march=native', '-std=c++20')
GROUPS = ('regular','mixed','random','split','zones','patch','othermixed','otherrandom','islands','drift')


def getrows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    by_id={int(r['case']):r for r in rows}
    if len(rows)!=len(by_id):
        raise ValueError(f'duplicate case in {path.name}')
    return by_id


def unpack(out):
    out.mkdir(exist_ok=False,parents=True)
    expected=getrows(RESULTS/'manifest.csv')
    ids=[]
    for line in DATA.read_bytes().splitlines():
        i,n,*items=map(int,line.split())
        raw=''.join('%d %d %d %d\n'%tuple(items[j:j+4]) for j in range(0,len(items),4)).encode('ascii')
        if len(items)!=4*n or n!=int(expected[i]['n']) or sha256(raw).hexdigest()!=expected[i]['sha256']:
            raise ValueError(f'wrong board {i}')
        ids.append(i)
        (out/f'{i}.txt').write_bytes(raw)
    if sorted(ids)!=list(range(1280)):
        raise ValueError('incomplete dataset')
    shutil.copyfile(RESULTS/'manifest.csv',out/'manifest.csv')
    return ids


def run(*args,cwd=None,env=None):
    print('>',*args,flush=True)
    subprocess.run([str(a) for a in args],cwd=cwd,env=env,check=True)


def compile_tool(src,exe,include=None,previous=False):
    src=Path(src)
    run(os.environ.get('CXX','clang++'),*FLAGS,'-I',include or ROOT/'solver',
        *(['-DPREVIOUS'] if previous else []),src,'-o',exe)
    return exe


def old_headers(path):
    # 对照组使用相同的模型和引擎。实际修改过的文件由历史备份恢复。
    path.mkdir()
    for f in (ROOT/'solver').iterdir():
        if f.suffix not in ('.inc','.hpp'):
            continue
        old=BASE/f.name
        if f.name in ('known.hpp','frontier.hpp','context.hpp','predict.inc'):
            continue
        if f.name in ('core.hpp','tree.hpp','guess.hpp','networks.hpp') and not old.is_file():
            raise ValueError(f'missing original {f.name}')
        portable=platform.machine().lower() not in ('aarch64','arm64') and f.name in ('guess.hpp','networks.hpp')
        shutil.copyfile(old if old.is_file() and not portable else f,path/f.name)
    return path


def from_seed(out):
    sys.path.insert(0,str(ROOT/'verification'))
    from tools.make import make_set
    exe=compile_tool(ROOT/'verification/tools/levels.cpp',out/'levels')
    for name,seed,count,want in [
        ('generated',872004821,128,RESULTS/'manifest.csv'),
        ('learn',574160283,256,TRAIN/'learn.csv'),
        ('verify',275931482,32,TRAIN/'verify.csv')
    ]:
        folder=out/name
        make_set(folder,ROOT,seed,count,GROUPS,exe)
        if (folder/'manifest.csv').read_bytes()!=want.read_bytes():
            raise ValueError(f'{name} manifest does not match. Check toolchain and generator.')
        print('verified',name,count*len(GROUPS))


def train(out):
    example=compile_tool(TRAIN/'example.cpp',out/'example')
    for tag,labels in [('learn',220168),('verify',6826)]:
        ids=out/(tag+'.ids')
        ids.write_text(''.join(f'{i}\n' for i in sorted(getrows(out/tag/'manifest.csv'))))
        dst=out/(tag+'.all')
        run(example,out/tag,ids,dst,int(tag=='learn'))
        if dst.stat().st_size!=labels*4*872:
            raise ValueError(f'wrong number of samples for {tag}')
    run(sys.executable,TRAIN/'calibrate.py',cwd=out)
    run(sys.executable,TRAIN/'export_net.py',out/'predict.npz',out/'predict.inc')


def clean_env(jobs):
    env=os.environ.copy()
    for k in ('TRACE','DEAL','RULE','ADAPT','REPEAT_REAL','MULTIPLIER','GUARD','KEEP'):
        env.pop(k,None)
    return dict(env,JOBS=str(jobs),NT='1',REVIEW='1',HARD='10',MILLIS='0',MOST='12')


def compare(out,order,jobs,full,actual):
    env=clean_env(jobs)
    ids=out/'hold.ids'
    cases=sorted(order) if full else order[:10]
    ids.write_text(''.join(f'{k}\n' for k in cases))
    first=old_headers(out/'previous')
    if actual:
        from whole import make
        make(out/'actual', *actual)
    for name,tag,include in [('current','before',first),('ordered','after',ROOT/'solver')]:
        app=compile_tool(HERE/'race.cpp',out/name,include,name=='current')
        csv_file=out/f'{name}.hold.csv'
        run(app,ROOT/'solver/net.bin',out/'hold',240,ids,csv_file,env=env)
        rows=getrows(csv_file)
        if set(rows)!=set(cases) or any(int(r['invalid']) for r in rows.values()):
            raise ValueError('incomplete run or illegal action')
        reference=RESULTS/csv_file.name
        if reference.exists():
            old=getrows(reference)
            mismatches=[i for i in cases if rows[i]['path']!=old[i]['path']]
            print(name,'different search paths',len(mismatches),'of',len(cases))
        print(name,'wins',sum(int(r['win']) for r in rows.values()),'of',len(rows))
        if actual:
            run(app,ROOT/'solver/net.bin',out/'actual',240,out/'actual/ids',
                out/f'real-{tag}.csv',env=dict(env,REPEAT_REAL='1'))
    predict=compile_tool(HERE/'reveal.cpp',out/'reveal')
    run(predict,out/'hold',ids,out/'paired-reveal.csv',env=env)
    if set(getrows(out/'paired-reveal.csv'))!=set(cases):
        raise ValueError('incomplete prediction results')
    if full:
        from verify_results import compare as paired
        print(paired(getrows(out/'current.hold.csv'),getrows(out/'ordered.hold.csv'),
                     getrows(out/'hold/manifest.csv'))['all'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path,help='新建目录，保留全部输出')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--smoke',action='store_true',help='每类一局，两版求解并核验预测')
    mode.add_argument('--full',action='store_true',help='两版各 1280 局，并对照预测')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--from-seed',action='store_true',help='从随机种子再生三套牌并检查所有摘要')
    p.add_argument('--train',action='store_true',help='从种子再生数据并用 CPU 重训，不替换线上模型')
    p.add_argument('--actual',type=Path,nargs=2,metavar=('FIRST','SECOND'),help='两份已通关实机日志的目录，仅采集机可选')
    a=p.parse_args()
    if a.out.exists() or not 1<=a.jobs<=32 or (a.actual and not (a.smoke or a.full)):
        p.error('请提供新目录和 1 到 32 之间的 jobs，实际日志需要配合 --smoke 或 --full')
    out=a.out.resolve()
    ids=unpack(out/'hold')
    print('verified',len(ids),'boards')
    if a.from_seed or a.train:
        from_seed(out)
    if a.train:
        train(out)
    if a.smoke or a.full:
        compare(out,ids,a.jobs,a.full,a.actual)


if __name__=='__main__':
    main()
