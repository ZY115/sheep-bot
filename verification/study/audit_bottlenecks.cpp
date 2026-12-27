// Play first. Only afterwards check which recognized cards had hidden
// geometric predecessors and which proposed schedules really used them.
#define STUDY_PATH_ONLY
#include "forensics.cpp"
#include <bit>
#include "audit_suffix.hpp"
namespace {
using C=lane::Bottlenecks;
using F=lane::Frontier;
using Bits=C::Bits;
using G=lane::Skyline;
void ok(bool b){if(!b)throw std::logic_error("invalid dependency audit");}
struct Count {
  int frames=0,skip=0,complete=0,wide=0,overflow=0,limit=0,trivial=0,dark=0,blocked=0,joint=0,allBlocked=0,offers=0,uncertain=0;
  struct Bin {int feasible=0,dependent=0,removed=0,miscount=0,saved=0;};
  Bin bin[3]{};
  bool fallback(const View& v,const G& g,int pick,const Board& b,const State& state,const std::vector<int>& ids){
    using namespace exact_suffix;
    if(g.n>Graph::Capacity)return false;
    U unseen=0;
    for(int j=0;j<g.n;++j)if(!v.lit[j]){
      for(int a:b.above[ids[j]])if(!state.gone[a]&&state.type[a]==UNKNOWN){
        unseen|=Graph::bit(j);break;
      }
    }
    auto direct=std::make_unique<Direct>();
    auto& q=*direct;
    if(!q.init(v,g,unseen))return false;
    Bin one[3]{};
    U base=0;
    int at=0;
    for(int h=0;h<3;++h){
      auto pred=q.at(pick,h+1,false);
      if(q.cut)return false;
      if(!pred.success)break;
      at=h+1;
      base=pred.forced;
      auto real=unseen?q.at(pick,h+1,true):pred;
      if(q.cut)return false;
      one[h].feasible=1;
      one[h].dependent=bool(base);
      one[h].removed=bool(base&unseen);
      one[h].miscount=!real.success;
      if(!real.success)for(U m=q.lit;m;m&=m-1){
        if(q.at(Direct::one(m),h+1,true).success){one[h].saved=1;break;}
        if(q.cut)return false;
      }
      ok(!one[h].removed||one[h].miscount);
    }
    bool another=false;
    if(at&&base)for(U m=q.lit;m;m&=m-1){
      auto alt=q.at(Direct::one(m),at,false);
      if(q.cut)return false;
      if(alt.success&&alt.forced!=base&&(base&alt.forced)==alt.forced){
        another=true;break;
      }
    }
    if(q.cut)return false;
    ++complete;
    dark+=Graph::count(q.dim);
    blocked+=Graph::count(unseen);
    joint+=Graph::count(unseen&q.g.enabled);
    allBlocked+=bool(unseen&q.g.enabled);
    for(int h=0;h<3;++h){
      bin[h].feasible+=one[h].feasible;
      bin[h].dependent+=one[h].dependent;
      bin[h].removed+=one[h].removed;
      bin[h].miscount+=one[h].miscount;
      bin[h].saved+=one[h].saved;
    }
    offers+=another;
    uncertain+=bool(another&&(base&unseen));
    return true;
  }
  void assess(const View& v,int kinds,int pick,const Board& b,const State& state,const std::vector<int>& ids){
    ++frames;
    G g;
    if(!g.read(v,kinds)){++skip;return;}
    // A bright-only witness suffices to certify zero indispensable dim tiles.
    // After paying for the actual pick, consume pairs, singles, then empty
    // suits. Each clearance refunds the number staged before starting it.
    const auto& q=g.q;
    int t=v.type[pick],done=q.held[t]==2,held=q.slot+1-3*done;
    ok(held<7&&q.free[t]>0);
    int stock[3]{};
    for(int i=0;i<kinds;++i){
      int start=(q.held[i]+(i==t))%3;
      int triples=(start+q.free[i]-(i==t))/3;
      if(triples){++stock[start];stock[0]+=triples-1;}
    }
    for(int k=2;k>=0;--k)if(held+3-k<=7){done+=stock[k];held-=k*stock[k];}
    if(done>=3){
      ++trivial;
      for(auto& h:bin)++h.feasible;
      return;
    }
    auto slow=[&](){if(!fallback(v,g,pick,b,state,ids))++skip;};
    if(v.type.size()>C::Width){++wide;slow();return;}
    F seen;
    if(!seen.prepare(v,g,3,0)){++skip;return;}
    Bits impossible=0,dim=0;
    for(int j=0;j<g.n;++j)if(!v.lit[j]){
      dim|=C::bit(j);
      for(int a:b.above[ids[j]])if(!state.gone[a]&&state.type[a]==UNKNOWN){
        impossible|=C::bit(j);break;
      }
    }
    F reduced=seen;
    for(int i=0;i<g.n;++i)if(seen.closure[i]&impossible){
      reduced.color[seen.suit[i]]&=~F::bit(i);
      reduced.enabled&=~F::bit(i);
      reduced.closure[i]=0;
    }
    C predicted{},actual{};
    if(!predicted.evaluate(seen,3,1000000)){++(predicted.num>C::Limit?overflow:limit);slow();return;}
    bool test=impossible&seen.enabled;
    if(test&&!actual.evaluate(reduced,3,1000000)){++(actual.num>C::Limit?overflow:limit);slow();return;}
    dark+=C::count(dim);
    blocked+=C::count(dim&impossible);
    joint+=C::count(impossible&seen.enabled);
    allBlocked+=bool(test);
    ok(predicted.legal&C::bit(pick));
    if(test)ok(actual.legal==predicted.legal);
    int at=0;
    for(int h=0;h<3;++h){
      Bits pred=predicted.support[h];
      Bits real=test?actual.support[h]:pred;
      ok((real&~pred)==0);
      if(!(pred&C::bit(pick)))continue;
      ++bin[h].feasible;
      Bits need=predicted.critical[h][pick]&dim;
      bin[h].dependent+=bool(need);
      if(need&impossible){
        ++bin[h].removed;
        ok(!(real&C::bit(pick)));
      }
      if(!(real&C::bit(pick))){
        ++bin[h].miscount;
        bin[h].saved+=real!=0;
      }
      at=h+1;
    }
    if(!at)return;
    Bits base=predicted.critical[at-1][pick]&dim;
    bool another=false;
    for(Bits z=predicted.support[at-1];z;z&=z-1){
      Bits alt=predicted.critical[at-1][C::first(z)]&dim;
      another|=(alt!=base&&(base&alt)==alt);
    }
    offers+=another;
    uncertain+=bool(another&&(base&impossible));
  }
};
std::string auditOne(const Level& l,int id,const Path& path){
  Count c;
  Level visible;visible.b=l.b;
  auto s=fresh(l);
  std::array<int,MAXT> name;name.fill(-1);
  int distinct=0;
  for(auto& click:path.moves){
    for(int j=0;j<l.b.n;++j)if(s.type[j]==UNKNOWN&&l.b.visible(j,s.gone)>=SEEN){
      int& t=name[l.type[j]];if(t<0)t=distinct++;
      s.type[j]=t;
    }
    std::vector<int> ids;
    visible.type=s.type;
    const auto v=screen(visible,s,ids);
    int i=click.pick;
    int pick=int(std::find(ids.begin(),ids.end(),i)-ids.begin());
    ok(pick<int(ids.size())&&v.lit[pick]&&!s.gone[i]);
    c.assess(v,std::max(15,distinct),pick,l.b,s,ids);
    int n=int(s.bar.size());
    s.gone[i]=1;s.bar.push_back(0);
    s.last=insertBar(s.bar.data(),n,s.type[i])?-1:i;
    s.bar.resize(n);
    ok(n<7);
  }
  std::ostringstream out;
  out<<id<<','<<l.b.n<<','<<path.moves.size()<<','<<path.fingerprint<<','<<c.frames<<','<<c.skip<<','<<c.complete<<','<<c.wide<<','<<c.overflow<<','<<c.limit<<','<<c.trivial
     <<','<<c.dark<<','<<c.blocked<<','<<c.joint<<','<<c.allBlocked<<','<<c.offers<<','<<c.uncertain;
  for(auto h:c.bin)out<<','<<h.feasible<<','<<h.dependent<<','<<h.removed<<','<<h.miscount<<','<<h.saved;
  out<<'\n';return out.str();
}
}
int main(int argc,char** argv){
  if(argc!=5||fs::exists(argv[3]))return 1;
  auto p=std::make_unique<PolicyInput>();p->load();
  ok(!p->flow.chain&&!p->flow.routes.price);
  int jobs=std::stoi(argv[4]);
  ok(jobs>0&&jobs<=16);
  std::ifstream ids(argv[2]);
  std::vector<int> tasks;int id;
  while(ids>>id)tasks.push_back(id);
  ok(!tasks.empty()&&ids.eof());
  std::vector<std::string> result(tasks.size());
  share(jobs,int(tasks.size()),[&](int j){
    int i=tasks[j];
    std::ifstream src(fs::path(argv[1])/(std::to_string(i)+".txt"));
    Level l;Pos pos;int t;
    while(src>>pos.x>>pos.y>>pos.z>>t){l.b.pos.push_back(pos);l.type.push_back(t);}
    ok(src.eof()&&!l.type.empty());
    l.b.build();
    auto line=play(l,*p);
    result[j]=auditOne(l,i,line);
  });
  std::ofstream f(argv[3]);
  f<<"case,n,steps,path,frames,skip,fallback,wide,overflow,limit,trivial,dim,blocked,unseen,clipped,subset,avoidable";
  for(int h=1;h<=3;++h)for(auto name:{"compatible","must","direct","lost","other"})f<<','<<name<<h;
  f<<'\n';
  for(auto& line:result)f<<line;
  f.close();ok(bool(f));std::cout<<tasks.size()<<" paths checked\n";
}
