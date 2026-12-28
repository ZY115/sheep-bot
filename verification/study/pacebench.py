"""Study algorithms, using the exact CPU v1 board order and timing boundaries.

These v1-input study variants are NOT v1. Network inference sees public
features only. The feature recording pass has a single worker and is untimed.
"""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from build import HERE,ROOT,edit
from decider import parameters
from run import BASE,indexed,rows,sha


def setup(folder):
    src,driver=folder/'race.cpp',folder/'driver.hpp'
    for file in ['driver.hpp','version.hpp','data.hpp']:
        shutil.copyfile(ROOT/'benchmark'/file,folder/file)
    (folder/'gpu').mkdir(exist_ok=True)
    for p in (HERE/'gpu').glob('*.h*'):
        shutil.copyfile(p,folder/'gpu'/p.name)
    edit(src,'#include "metrics.hpp"','''#include "metrics.hpp"
namespace capture {
const auto setting=[](const char* key,int def){auto p=std::getenv(key);return p?std::stoi(p):def;};
const uint64_t offset=setting("STUDY_OFFSET",0);
inline std::ofstream features;
}''')
    edit(src,'a.n=L.b.n; Client cli;','a.n=L.b.n; Client cli; cli.offset=capture::offset;')
    edit(folder/'gpu/flow.hpp','    int n=int(rows.size());','''    int n=int(rows.size());
    if(capture::features.is_open()){
      if(!model.publicInputs||model.tactical||attention||n<1||n>64)
        throw std::runtime_error("expected a 192-column public actor");
      capture::features.write(reinterpret_cast<const char*>(&n),4);
      for(const auto& row:rows)
        capture::features.write(reinterpret_cast<const char*>(row.sum),192*4);
    }''')
    edit(driver,'    output[i]=one(p.board,p.id,net,b);','''    study::Record r; study::record=&r;
    output[i]=one(p.board,p.id,net,b);study::record=nullptr;''')
    edit(driver,'  auto all=loadInputs();','''  repeats=capture::setting("STUDY_REPEATS",3);
  study::guardLevel=capture::setting("GUARD",4);
  require(repeats>=1 && repeats<=21 && repeats%2 && count==80,"80 cases and odd repeat count only");
  const bool collect=capture::setting("STUDY_CAPTURE",0);
  require(!collect||(jobs==1&&repeats==1),"single-worker feature capture");
  auto all=loadInputs();''')
    old=driver.read_text(encoding='utf8')
    a=old.index('  const fs::path base=')
    b=old.index('  require(fs::create_directory(dir)',a)
    edit(driver,old[a:b],'''  require(std::getenv("STUDY_FOLDER")!=nullptr,"missing output");
  const fs::path dir=std::getenv("STUDY_FOLDER");
''')
    edit(driver,'  std::vector<Result> results;','''  if(collect){
    capture::features.open(dir/"features.dat",std::ios::binary);
    require(bool(capture::features),"cannot write features");
  }
  std::vector<Result> results;''')
    old=driver.read_text(encoding='utf8')
    a=old.index('  if(count==80 && repeats==3){')
    b=old.index('  std::ofstream info',a)
    edit(driver,old[a:b],'''  if(collect){
    capture::features.close();require(bool(capture::features),"feature output");
  }
''')
    edit(driver,'  std::cout<<"Sheep CPU v1 ','  std::cout<<"Study with v1 inputs ')
    edit(driver,'<<std::setprecision(2)<<"CPU v1 ','<<std::setprecision(2)<<"Study with v1 inputs ')
    edit(driver,'log<<codeVersion','log<<"study-"<<codeVersion')


def run(args):
    exe=BASE/args.build/'boardrate.exe'
    config=exe.with_suffix('.json')
    assert sha(exe)==json.loads(config.read_text())['exe']
    folder=BASE/args.tag
    folder.mkdir(parents=True,exist_ok=False)
    ref=ROOT/'benchmark/reference'
    records={}
    for arch in ['m1-pro','9800x3d-16']:
        records[arch]=rows(ref/arch/'summary.csv')[-1]
    meta=dict(build=sha(config),boards=sha(ROOT/'benchmark/boards.v1.dat'),reference=records,runs={})
    for offset in args.offsets:
        for arm in args.arms:
            tag=arm+'-'+str(offset)
            dst=folder/tag
            opts=parameters(arm)
            opts.update(STUDY_OFFSET=str(offset),STUDY_FOLDER=dst.as_posix(),GUARD='0' if arm!='stock' else '4',
                        STUDY_REPEATS=str(args.repeats),STUDY_CAPTURE=str(int(args.capture)))
            env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
            env.update(opts)
            print(tag,flush=True)
            subprocess.run([exe,'--jobs',str(args.jobs)],env=env,check=True)
            cases=indexed(dst/'round-1.csv')
            history=indexed(ref/'9800x3d-16/round-1.csv')
            assert list(cases)==list(history) and all(r['n']==history[i]['n'] for i,r in cases.items())
            for k in range(2,args.repeats+1):
                data=indexed(dst/f'round-{k}.csv')
                assert list(cases)==list(data)
                for i,r in data.items():assert all(r[q]==cases[i][q] for q in r if q!='ms')
            summary=rows(dst/'summary.csv')[-1]
            run=dict(env=opts,summary=summary,changed_vs_v1=sum(r['path']!=history[i]['path'] for i,r in cases.items()),
                     weights={k:sha(v) for k,v in opts.items() if v.endswith('.bin')},
                     hashes={p.name:sha(p) for p in dst.iterdir() if p.suffix in ('.csv','.dat')})
            meta['runs'][tag]=run
            print(summary,'paths_changed',run['changed_vs_v1'],flush=True)
            (folder/'info.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('arms',nargs='+')
    p.add_argument('--build',default='v31')
    p.add_argument('--offsets',type=int,nargs='+',default=[0])
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--capture',action='store_true')
    run(p.parse_args())
