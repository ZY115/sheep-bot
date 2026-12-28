"""Build the Windows study harness without changing CPU v1 or the Mac executable.

Instrument disposable copies. Exact single-match anchors deliberately fail on
source drift. The unmodified judge in blind/race.cpp owns all hidden labels.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOLVER = ROOT / 'solver'
TARGET = ('-target', 'x86_64-windows-gnu', '-mcpu=x86_64_v3', '-std=c++20',
          '-O3', '-fno-sanitize=all', '-s')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def edit(path, old, new):
    s = path.read_text(encoding='utf8')
    if s.count(old) != 1:
        raise ValueError(f'check instrumentation for {path.name}: {old!r}')
    path.write_text(s.replace(old, new), encoding='utf8', newline='\n')


def stage(folder, variant):
    folder.mkdir(parents=True, exist_ok=True)
    src = folder/'race.cpp'
    shutil.copyfile(ROOT/'verification/blind/race.cpp', src)
    for item in SOLVER.iterdir():
        if item.suffix in ('.hpp', '.inc'):
            shutil.copyfile(item, folder/item.name)
    core, tree = folder/'core.hpp', folder/'tree.hpp'
    edit(src, '#include "screen.hpp"', '#include "metrics.hpp"\n#include "screen.hpp"')
    edit(src, 'struct Client {', '#include "policy.hpp"\nstruct Client {')
    edit(src, '    Muse muse(', '''    study::begin(v,budget,round);
    const auto inferenceStart=Clock::now();
    Muse muse(''')
    edit(src, 'return muse(guesses,now);', '''auto g=muse(guesses,now);
      study::guessed(g,inferenceStart);
      return g;''')
    edit(src, 'if(budget.blindMode)protectKnown(v,result);',
         'if(budget.blindMode)study::guard(v,result,budget);')
    edit(src, '    return result;', '    study::plan(result,round);\n    return result;')
    edit(src, '    const Client before=cli;', '    study::step(a.steps);\n    const Client before=cli;')
    edit(src, '    triple=false;', '    study::action(answer,a.review,a.change,t0);\n    triple=false;')
    edit(src, '      triple |= hit;', '      study::click(a.steps,hit);\n      triple |= hit;')
    edit(src, '#include "../../benchmark/driver.hpp"', '#include "driver.hpp"')
    edit(tree, '    table.reserve(many);', '    study::Timer sample(study::SAMPLE);\n    table.reserve(many);')
    edit(tree, '  Tree tree(bud, c);', '  study::Timer searchTime(study::TREE);\n  Tree tree(bud, c);')
    edit(tree, 'sim.salt = r.next();', 'sim.salt = r.next(); study::sample(sim);')
    edit(folder/'net.hpp', 'void out(const float* acc, float* y) const {',
         'void out(const float* acc, float* y) const { study::Timer inference(study::MODEL);')
    edit(core, '  void build() {', '  void build() { study::Timer graph(study::GRAPH);')
    if variant in ('ltr', 'rtl'):
        args = 'a,b' if variant=='ltr' else 'b,a'
        edit(folder/'deal.hpp','trade(r.below(T), r.below(T));',
             '{ const int a=r.below(T); const int b=r.below(T); trade('+args+'); }')
    if variant == 'ties':
        edit(tree, 'return x.first > y.first;',
             'return x.first!=y.first ? x.first>y.first : x.second<y.second;')
    if variant in ('trial','agent','boardrate','scope'):
        from experiments import tune
        tune(folder)
    if variant in ('agent','boardrate','scope'):
        from experiments import guided
        guided(folder)
    if variant=='scope':
        # The extra camera model is isolated from the official blind judge.
        edit(src,'#include "screen.hpp"','#include "screen.hpp"\n#include "survey.hpp"')
        edit(src,'  while(a.steps<a.n){','''  const int permission=survey::permission(survey::profile(),id);
  while(a.steps<a.n){''')
        edit(src,'L.b.visible(i,s.gone)>=SEEN','survey::revealed(L.b,i,s.gone,permission)')
    if variant=='boardrate':
        from pacebench import setup
        setup(folder)
    if variant=='roots':
        from rootstudy import setup
        setup(folder)
    if variant=='priors':
        from priors import setup
        setup(folder)
    if variant=='course':
        from course import setup
        setup(folder)
    return src


def compile_study(zig, out, variant, extra=()):
    f = out/(variant+'-src')
    src = stage(f,variant)
    exe = out/(variant+'.exe')
    flags = ['-ffast-math']
    if variant=='strict':
        flags=['-fno-fast-math','-ffp-contract=off']
    elif variant=='contract':
        flags+=['-ffp-contract=off']
    args = [zig, 'c++', *TARGET, *flags, '-DSTATION', '-I'+str(f), '-I'+str(HERE),
            *extra, str(src), '-o', str(exe)]
    print(' '.join(map(str,args)), flush=True)
    subprocess.run(args,check=True)
    files = [*f.glob('*.*'),*HERE.glob('*.hpp'),HERE/'build.py',SOLVER/'net.bin',SOLVER/'blind.bin']
    if variant in ('trial','agent','boardrate','scope'):
        files.append(HERE/'experiments.py')
    if variant in ('agent','boardrate','scope'):
        files.extend((HERE/'gpu').glob('*.h*'))
    if variant=='boardrate':
        files.extend([HERE/'pacebench.py',f/'gpu/flow.hpp'])
    if variant in ('roots','priors','course'):
        files.append(HERE/'rootstudy.py')
    if variant=='course':
        files.append(HERE/'course.py')
    if variant=='priors':
        files.append(HERE/'priors.py')
    config = dict(variant=variant, compiler=subprocess.check_output([zig,'version'],text=True).strip(),
                  flags=[*TARGET,*flags,'-DSTATION',*extra], exe=sha(exe),
                  sha256={i.name:sha(i) for i in files}, git=subprocess.check_output(
                      ['git','rev-parse','HEAD'],text=True).strip())
    config['staged']={i.relative_to(f).as_posix():sha(i) for i in sorted(f.rglob('*')) if i.is_file()}
    (out/(variant+'.json')).write_text(json.dumps(config,indent=2)+'\n')
    return exe


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('variants',nargs='+',choices=['base','strict','contract','ltr','rtl','ties','trial','agent','roots','boardrate','priors','course','scope'])
    cli.add_argument('--out',type=Path,default=Path('out/study/build'))
    cli.add_argument('--zig',default=os.environ.get('ZIG','zig'))
    opts=cli.parse_args()
    for name in opts.variants:
        compile_study(opts.zig,opts.out.resolve(),name)
