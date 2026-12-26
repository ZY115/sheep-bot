// Generate reference surface features using the repository's actual screen()
// projection. Frame indices are translated back to the judge only after picking.
#include "screen.hpp"
#include "public.hpp"
#include "diverse.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace sheep;
struct Frame {
  int tile=-1;
  float x[lane::D];
};
int main(int argc,char**argv){
  if(argc!=4||std::filesystem::exists(argv[1]))return 1;
  int count=std::stoi(argv[2]);uint64_t seed=std::stoull(argv[3]);
  std::ofstream out(argv[1],std::ios::binary);
  int total=0;
  std::vector<Frame> frames(286);
  for(int i=0;i<count;++i){
    Rng r(seed+i);
    Level l=practice::diversified(r);
    Level visible;visible.b=l.b;
    auto s=fresh(l);
    frames.assign(286,Frame{});
    int n=0;
    while(n<l.b.n){
      look(l,s);
      visible.type=s.type;
      std::vector<int> id;
      auto v=screen(visible,s,id);
      lane::Public q;
      if(!q.read(v))break;
      auto& f=frames[n];
      float best=-1.e20f;
      int act=-1;
      for(size_t k=0;k<v.lit.size();++k){
        float x[lane::D];
        if(!q.features(int(k),x))continue;
        const float score=x[27]+x[68]+4*x[54]+1.5f*x[72]+2*x[40]+x[17]+r.real();
        if(score>best){
          best=score;
          act=int(k);
          std::memcpy(f.x,x,sizeof x);
        }
      }
      if(act<0)return 2;
      int tile=f.tile=id[act],t=v.type[act];
      s.gone[tile]=true;
      int len=int(s.bar.size());s.bar.push_back(0);
      s.last=insertBar(s.bar.data(),len,t)?-1:tile;
      if(len>=CAP)return 3;
      s.bar.resize(len);
      ++n;
    }
    total+=n;
    out.write(reinterpret_cast<char*>(frames.data()),frames.size()*sizeof(Frame));
  }
  out.close();
  std::cout<<count<<" public projections, "<<total<<" active frames\n";
  return out?0:5;
}
