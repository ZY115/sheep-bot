// 采集训练样本。走法只依赖投影后的画面，完整局面只负责发放新标签。
#include "screen.hpp"
#include "context.hpp"
#include <cstdio>
#include <fstream>
#include <cassert>
using namespace sheep;
struct Sample {
  float id,step,types,seen,label,action,sys,lit;
  Context::Row f[18]{};
};
static_assert(sizeof(Sample)==(8+18*Context::D)*4);
static int pick(const View& v) {
  std::array<int,MAXT> bar{},free{};
  for(int t:v.bar)++bar[t];
  for(size_t i=0;i<v.type.size();i++)if(v.lit[i])++free[v.type[i]];
  int best=-1,score=-1;
  for(size_t i=0;i<v.type.size();i++)if(v.lit[i]) {
    const int t=v.type[i];
    if(v.bar.size()>=CAP-1 && bar[t]<2)continue;
    int q=2000*(bar[t]==2) + 250*(bar[t]+free[t]>=3) + 60*bar[t] + 8*std::min(free[t],3);
    for(size_t j=0;j<v.pos.size();j++)if(!v.lit[j] && Board::overlap(v.pos[i],v.pos[j]))q+=7;
    q+=std::min(8,v.pile[i]);
    if(q>score)score=q,best=int(i);
  }
  return best;
}
static void collect(int id,const std::string& dir,FILE* f,bool train){
  Level g;std::ifstream in(dir+"/"+std::to_string(id)+".txt");
  Pos pos;int t;
  while(in>>pos.x>>pos.y>>pos.z>>t){g.b.pos.push_back(pos);g.type.push_back(t);}
  assert(in.eof() && !g.type.empty());
  g.b.build();State s=fresh(g);Level pub;pub.b=g.b;
  std::array<int,MAXT> name;name.fill(-1);int k=0;
  Rng r(128+id);
  for(int step=0;step<g.b.n;step++){
    for(int i=0;i<g.b.n;i++)if(s.type[i]==UNKNOWN && g.b.visible(i,s.gone)>=SEEN){
      auto& code=name[g.type[i]];if(code<0)code=k++;
      s.type[i]=code;
    }
    pub.type=s.type;std::vector<int> ix;
    View v=screen(pub,s,ix);
    const int x=pick(v);if(x<0)break;
    if((step+(train?id:0))%(train?5:3)==0){
      int types=std::max(15,k)+1;
      Context state(v,types);
      assert(types<=18 && state.distinct==k && v.hidden<0 && !v.moves && !v.shuffles && !v.undos);
      auto sample=[&](int a){
        const int i=ix[a];assert(v.lit[a] && !s.gone[i]);
        Sample q{float(id),float(step),float(types),float(k),0,float(a),float(a==x),0};
        state.features(v,a,q.f);
        s.gone[i]=1;bool any=false;
        for(int j=0;j<g.b.n;++j)if(s.type[j]==UNKNOWN && Board::overlap(g.b.pos[i],g.b.pos[j]) && g.b.visible(j,s.gone)>=SEEN){
          int label=name[g.type[j]];
          q.label=float(label<0?k:label);
          q.lit=float(g.b.visible(j,s.gone)==1);
          if(std::fwrite(&q,sizeof(q),1,f)!=1)std::abort();
          any=true;
        }
        s.gone[i]=0;
        return any;
      };
      int n=sample(x);
      if(train){
        size_t start=size_t(r.below(int(v.lit.size())));
        for(size_t j=0;j<v.lit.size()&&n<3;j++){
          int a=int((start+j)%v.lit.size());
          if(v.lit[a] && a!=x)n+=sample(a);
        }
      }
    }
    int idx=ix[x];assert(g.b.visible(idx,s.gone)==1);
    s.gone[idx]=1;
    int slots=int(s.bar.size());s.bar.push_back(0);
    bool hit=insertBar(s.bar.data(),slots,s.type[idx]);s.bar.resize(slots);s.last=hit?-1:idx;
    assert(slots<CAP);
  }
}
int main(int argc,char** argv){
  if(argc!=5)return 1;
  std::ifstream ids(argv[2]);int id;
  FILE* f=std::fopen(argv[3],"wb");assert(f);
  while(ids>>id)collect(id,argv[1],f,atoi(argv[4]));
  return std::fclose(f);
}
