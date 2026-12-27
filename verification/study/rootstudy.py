"""Root-only ablation in disposable copies. The public decide port has no judge."""
import argparse
import shutil
import subprocess
from pathlib import Path
from build import HERE, SOLVER, TARGET, edit


def tree_edit(folder,src):
    edit(src, '#include "screen.hpp"' if src.name=='race.cpp' else '#include "guess.hpp"',
         '#include "roots.hpp"\n#include "'+('screen' if src.name=='race.cpp' else 'guess')+'.hpp"')
    core,tree=folder/'core.hpp',folder/'tree.hpp'
    sig='candidates(const Guess& g, int types, const Policy& p, const Budget& bud)'
    edit(core,sig,sig[:-1]+', bool tracing=false)')
    cond='if (hit ? now.d.cnt[t] != 2 : now.d.slot >= CAP - 1)'
    edit(core,cond+' continue;',cond+' { if(tracing) roots::reject(x.tile,hit?1:3); continue; }')
    edit(core,'if (dup) continue;', 'if (dup) { if(tracing) roots::reject(x.tile,2); continue; }')
    edit(tree,'candidates(g, types, p, bud)','candidates(g, types, p, bud, road!=nullptr)')
    anchor='for (auto& [tile, v] : prior) c.push_back({tile, v});'
    edit(tree,anchor,anchor+'''
  if(road&&roots::active){
    roots::active->geometry(gs);
    for(auto& v:c)if(auto* row=roots::active->get(v.tile))row->coarse=v.prior;
  }''')
    edit(tree,'if (int(c.size()) > bud.width) c.resize(size_t(bud.width));',
         'roots::filter(c,bud.width,road!=nullptr);')
    anchor='  std::vector<std::unique_ptr<Desk>> desks'
    edit(tree,anchor,'  roots::Tickets tickets(c,can,road!=nullptr,paired,bud.threads);\n'+anchor)
    edit(tree,'tree.start(can[size_t(k) % many])','tickets.select(tree,can[size_t(k) % many],c)')
    edit(tree,'if (proof >= 0) c[size_t(proof)].win =',
         'if(road&&roots::active && proof>=0)roots::active->proven=1;\n  if (proof >= 0) c[size_t(proof)].win =')


def setup(folder):
    src,driver=folder/'race.cpp',folder/'driver.hpp'
    tree_edit(folder,src)
    edit(src,'study::begin(v,budget,round);','study::begin(v,budget,round); roots::log->begin(v,budget,round);')
    anchor='    if(budget.blindMode)study::guard(v,result,budget);'
    edit(src,anchor,'    if(roots::active)roots::active->finish(result);\n'+anchor)
    edit(src,'study::plan(result,round);','study::plan(result,round); roots::log->end(result);')
    anchor='    for(auto& c:answer.c)if('
    edit(src,anchor,'    roots::log->flush(answer,a.review,a.change);\n'+anchor)
    # At this point the judge has recorded the final decision. In forced replays
    # only, execute the original public clicks to recreate the next observation.
    edit(src,'    bool end=false;','    reference.apply(a.steps,answer.line);\n    bool end=false;')
    edit(src,'  Level publicBoard;',
         '  Reference reference(id);\n  Level publicBoard;')
    edit(src,'      ++x;++a.steps;s.gone[i]=1;',
         '      roots::log->tap(a.steps+1,tile,i);\n      ++x;++a.steps;s.gone[i]=1;')
    edit(src,'struct Score {','#include "reference.hpp"\nstruct Score {')
    shutil.copyfile(HERE/'driver.hpp',driver)
    edit(driver,'    const int i=ids[k];','''    const int i=ids[k];
    roots::Log trace;roots::log=&trace;
    if(roots::logging)trace.open((out/std::to_string(i)).string(),i);''')
    edit(driver,'    study::record=nullptr;', '    trace.close();roots::log=nullptr;\n    study::record=nullptr;')


def port(zig,folder):
    folder.mkdir(parents=True,exist_ok=True)
    for h in SOLVER.iterdir():
        if h.suffix in ('.hpp','.inc') or h.name=='decide.cpp':
            shutil.copyfile(h,folder/h.name)
    src=folder/'decide.cpp'
    tree_edit(folder,src)
    edit(src,'  Plan a = think(','''  roots::Log audit;
  if(const char* file=std::getenv("STUDY_FILE")){
    audit.open(file,0);audit.begin(v,bud,0);
  }
  Plan a = think(''')
    anchor='  if(bud.blindMode && !bud.afterItem)protectKnown(v,a);'
    edit(src,anchor,'  if(roots::active)roots::active->finish(a);\n'+anchor+'''
  audit.end(a);audit.flush(a,0,0);audit.close();''')
    subprocess.run([zig,'c++',*TARGET,'-ffast-math','-I'+str(HERE),str(src),
                    '-o',str(folder.parent/'audit.exe')],check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('output',type=Path)
    cli.add_argument('--zig',default='zig')
    opts=cli.parse_args()
    port(opts.zig,opts.output/'audit-src')
