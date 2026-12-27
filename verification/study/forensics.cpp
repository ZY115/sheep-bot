// Re-run a public actor, then (and only then) give a separate judge its
// entire recorded path. Find the final opportunity to earn another triple.
#include "screen.hpp"
#include "gpu/observed.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iostream>
using namespace sheep;
namespace fs=std::filesystem;
namespace {
using lane::PolicyInput;
struct Plan {
  std::vector<Candidate> c;
  std::vector<int> line;
  double left=0;
};
struct Drop {
  int pick,part,slot,pile,plan;
  double margin;
};
struct Path {
  std::vector<Drop> moves;
  uint64_t fingerprint=0;
  int looks=0;
};
Path play(const Level& l,const PolicyInput& agent){
  Path out;
  Level visible;visible.b=l.b;
  auto s=fresh(l);
  std::array<int,MAXT> name;name.fill(-1);
  int distinct=0;
  Budget b;b.blindMode=true;b.most=12;b.threads=1;
  while(int(out.moves.size())<l.b.n){
    for(int i=0;i<l.b.n;i++)if(s.type[i]==UNKNOWN&&l.b.visible(i,s.gone)>=SEEN){
      int& t=name[l.type[i]];if(t<0)t=distinct++;
      s.type[i]=t;
    }
    std::vector<int> ids;
    visible.type=s.type;
    const auto v=screen(visible,s,ids);
    Plan plan;
    ++out.looks;
    if(!agent.flow.choose(v,std::max(15,distinct),b,plan,agent)){
      if(s.bar.size()!=6)throw std::logic_error("unsupported observation");
      for(int j=0;j<int(v.type.size());j++)
        if(v.lit[j]&&std::count(v.bar.begin(),v.bar.end(),v.type[j])==2)
          throw std::logic_error("missed exit");
      break;
    }
    const double margin=plan.c[0].prior-(plan.c.size()>1?plan.c[1].prior:0.);
    int part=0;
    for(int j:plan.line){
      const int i=ids[j],t=s.type[i];int n=int(s.bar.size());
      if(s.gone[i]||!v.lit[j]||t<0)throw std::logic_error("action");
      out.moves.push_back({i,part++,n,v.pile[j],int(plan.line.size()),margin});
      out.fingerprint=out.fingerprint*0x9E3779B97F4A7C15ull+uint64_t(i+1);
      s.gone[i]=1;s.bar.push_back(0);
      s.last=insertBar(s.bar.data(),n,t)?-1:i;
      s.bar.resize(n);
      if(n>=CAP)throw std::logic_error("overflow");
    }
  }
  return out;
}

// From here down only the post-game judge has access to hidden labels.
// A successful route to the first triple can always stop after <=room
// clicks. Enumerate up to three targets of one type and take their full
// ancestor closure. If it fits, any topological order reaches a triple by
// the last step (possibly earlier). Conversely every success contains such
// a target set and all the required blockers.
struct Route {
  const Level& l;
  const State& s;
  int count[MAXT]={},room,marked[MAXN]={},serial=0;
  std::vector<int> cards[MAXT];
  Route(const Level& l,const State& s):l(l),s(s),room(CAP-int(s.bar.size())){
    for(int t:s.bar)++count[t];
    for(int i=0;i<l.b.n;i++)if(!s.gone[i])cards[l.type[i]].push_back(i);
  }
  // mode 0: bright only, 1: recognized only (judge verifies all blockers),
  // 2: every card. A mode-1 route may require verifying a newly lit card.
  int cost(int i,int k,int mode){
    if(s.gone[i]||marked[i]==serial)return k;
    if(k>=room||(mode<2&&s.type[i]<0))return CAP+1;
    marked[i]=serial;++k;
    for(auto a:l.b.over[i])if(!s.gone[a.id]){
      if(!mode)return CAP+1;
      k=cost(a.id,k,mode);
      if(k>room)break;
    }
    return k;
  }
  bool possible(int mode){
    for(int t=0;t<MAXT;++t){
      int need=3-count[t];
      const auto& group=cards[t];
      if(need>room||need>int(group.size()))continue;
      for(int j=0;j<int(group.size());++j){
        ++serial;
        int n=cost(group[j],0,mode);
        if(n>room)continue;
        if(need==1)return true;
        for(int k=j+1;k<int(group.size());++k){
          ++serial;
          n=cost(group[k],cost(group[j],0,mode),mode);
          if(n>room)continue;
          if(need==2)return true;
          for(int a=k+1;a<int(group.size());++a){
            ++serial;
            if(cost(group[a],cost(group[k],cost(group[j],0,mode),mode),mode)<=room)return true;
          }
        }
      }
    }
    return false;
  }
  int evidence(){
    for(int m=0;m<3;++m)if(possible(m))return m;
    return 3;
  }
};

bool click(const Level& l,State& s,int i){
  if(s.gone[i]||s.type[i]<0)throw std::logic_error("path");
  s.gone[i]=1;
  int n=int(s.bar.size());s.bar.push_back(0);
  bool hit=insertBar(s.bar.data(),n,l.type[i]);s.bar.resize(n);
  if(n>=CAP)throw std::logic_error("blocked path");
  return hit;
}

// Independent check of the closure test by enumerating legal orders. Only
// used on short end segments. For mode 1 do not add newly exposed labels.
bool brute(const Level& l,State& s,int mode,int depth=0){
  if(s.bar.size()>=CAP)return false;
  for(int i=0;i<l.b.n;++i)if(!s.gone[i]&&(mode==2||s.type[i]>=0)){
    bool blocked=false;
    for(auto a:l.b.over[i])if(!s.gone[a.id]){blocked=true;break;}
    if(blocked||(mode==0&&depth&&l.b.visible(i,s.gone)<1.))continue;
    int t=l.type[i];
    if(std::count(s.bar.begin(),s.bar.end(),t)==2)return true;
    if(s.bar.size()+1==CAP)continue;
    s.bar.push_back(t);s.gone[i]=1;
    bool live=brute(l,s,mode,depth+1);
    s.bar.pop_back();s.gone[i]=0;
    if(live)return true;
  }
  return false;
}
std::string audit(const Level& l,int id,const Path& path){
  std::ostringstream row;
  row<<id<<','<<l.b.n<<','<<path.moves.size()<<','<<path.looks<<','<<path.fingerprint;
  if(int(path.moves.size())==l.b.n){
    row<<",-1,-1,-1,-1,-1,-1,-1,-1,-1,-1\n";
    return row.str();
  }
  // The last successful clear is the only possible restart of the clock.
  auto s=fresh(l);
  int first=0,step=0;
  for(auto& d:path.moves){
    s.type[d.pick]=l.type[d.pick];++step;
    if(click(l,s,d.pick))first=step;
  }
  if(s.bar.size()!=6)throw std::logic_error("wrong terminal");
  s=fresh(l);
  for(int k=0;k<first;++k){
    auto i=path.moves[k].pick;
    s.type[i]=l.type[i];click(l,s,i);
  }
  // Visibility is monotone as cards are removed.
  int m=-1;
  for(int k=first;k<=step;++k){
    look(l,s);Route r(l,s);
    int evidence=r.evidence();
    if(s.bar.size()>=4){
      auto copy=s;
      for(int i=0;i<l.b.n;i++)if(!s.gone[i]&&l.b.visible(i,s.gone)<1.)copy.type[i]=-1;
      if(brute(l,copy,0)!=(evidence==0)||brute(l,s,1)!=(evidence<=1)||brute(l,s,2)!=(evidence<=2))
        throw std::logic_error("route cross-check");
    }
    if(evidence==3){
      if(!k)throw std::logic_error("initial trap");
      const auto& d=path.moves[k-1];
      row<<','<<first<<','<<k<<','<<(k==first?3:m)<<','<<d.slot<<','<<d.part<<','<<d.plan
         <<','<<d.pile<<','<<d.margin<<','<<(step-k)<<','<<l.b.n-step<<'\n';
      return row.str();
    }
    m=evidence;
    if(k<step&&click(l,s,path.moves[k].pick))throw std::logic_error("stale restart");
  }
  throw std::logic_error("nonterminal recorded path");
}
}
#ifndef STUDY_PATH_ONLY
int main(int argc,char** argv){
  if(argc!=5||fs::exists(argv[3]))return 1;
  auto params=std::make_unique<PolicyInput>();
  params->load();
  std::vector<int> list;
  std::ifstream ids(argv[2]);int id;
  while(ids>>id)list.push_back(id);
  if(!ids.eof()||list.empty())return 2;
  std::ofstream log(argv[3]);
  log<<"case,n,steps,looks,path,last_clear,trap_after,evidence,before_slot,batch_index,batch_size,pile,plan_margin,forced_tail,left\n";
  std::mutex mutex;
  share(std::stoi(argv[4]),int(list.size()),[&](int j){
    int i=list[j];
    std::ifstream src(fs::path(argv[1])/(std::to_string(i)+".txt"));
    Level l;Pos p;int t;
    while(src>>p.x>>p.y>>p.z>>t){l.b.pos.push_back(p);l.type.push_back(t);}
    if(!src.eof()||l.type.empty())throw std::logic_error("board");
    l.b.build();
    auto path=play(l,*params);  // No judge verdicts go back into play.
    auto line=audit(l,i,path);
    std::lock_guard<std::mutex> hold(mutex);
    log<<line;
  });
  log.close();
  std::cout<<list.size()<<" paths checked\n";
  return log?0:3;
}
#endif
