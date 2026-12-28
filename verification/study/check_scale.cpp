// Client z coordinates carry ordering information, not metric depth.
// Verify invariance when a simulator view is re-encoded as client layers.
#include "screen.hpp"
#include "gpu/diverse.hpp"
#include "gpu/observed.hpp"
#include <iostream>
using namespace sheep;
struct Decision {
  std::vector<Candidate> c;
  std::vector<int> line;
  double left;
};
static bool identical(const Decision& a,const Decision& b){
  if(a.line!=b.line||a.c.size()!=b.c.size())return false;
  for(size_t i=0;i<a.c.size();i++)
    if(a.c[i].tile!=b.c[i].tile||a.c[i].prior!=b.c[i].prior)return false;
  return true;
}
int main(int argc,char** argv){
  if(argc!=3)return 1;
  int n=std::stoi(argv[1]),jobs=std::stoi(argv[2]);
  auto cfg=std::make_unique<lane::PolicyInput>();
  cfg->load();
  Budget bud;bud.blindMode=true;bud.most=12;
  std::atomic<int> checked=0,changed=0,first=0;
  share(jobs,n,[&](int k){
    Rng r(1573030011+k);
    Level l=practice::diversified(r),seen;
    seen.b=l.b;
    State s=fresh(l);
    while(true){
      look(l,s);
      seen.type=s.type;
      std::vector<int> ids;
      auto v=screen(seen,s,ids);
      Decision a,b;
      if(!cfg->flow.choose(v,std::max(15,l.types),bud,a,*cfg))break;
      for(size_t i=0;i<v.pos.size();++i)v.pos[i].z=v.lit[i]?1000:900+v.pos[i].z;
      for(auto& p:v.past)p.z+=3000;
      if(!cfg->flow.choose(v,std::max(15,l.types),bud,b,*cfg))return std::abort();
      checked++;changed+=!identical(a,b);first+=a.line[0]!=b.line[0];
      for(int j:a.line){
        int i=ids[j],t=l.type[i];
        if(s.gone[i]||!v.lit[j])std::abort();
        s.gone[i]=true;
        int len=int(s.bar.size());s.bar.push_back(0);
        s.last=insertBar(s.bar.data(),len,t)?-1:i;
        if(len>=CAP)std::abort();
        s.bar.resize(len);
      }
    }
  });
  std::cout<<checked<<" observations, "<<changed<<" score/line differences, "<<first<<" first decisions changed\n";
  return changed?2:0;
}
