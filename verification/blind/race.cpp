// 从屏幕可知的局面走到第一次失败或胜利。无道具、无重试、无真值提示。
#include <fstream>
#include <cstdio>
#include <sstream>
#include <iomanip>
#include "screen.hpp"
#include "tree.hpp"
#ifndef PREVIOUS
#include "known.hpp"
#endif
#if defined(SHEEP_ADAPTIVE) && SHEEP_ADAPTIVE >= 3
#include "networks.hpp"
using Models=sheep::Networks;
#else
using Models=sheep::Net;
#endif
using namespace sheep;
using Clock=std::chrono::steady_clock;
#ifdef STATION
static int setting(const char*,int def){return def;}
#else
static int setting(const char* name,int def){auto s=getenv(name);return s?atoi(s):def;}
#endif
template<class Choice> static bool needsItem(const Choice& c){
  if constexpr (requires { c.routeMoves; }) return c.routeMoves > 0;
  return false; // 最初版本没有完整路线的道具计数，仍逐一检查实际操作与道具建议。
}
struct Client {
  std::vector<Tower> memory; Law law;
  uint64_t offset=0;
  Plan decide(const View& v,const Models* models,Budget budget,int kinds,int round=0){
    // 与决定器的跨帧传值对齐。同一副无撤回的牌内，已经看见的锚点一直有效。
    std::map<std::array<int,12>,int> same;
    for(auto& t:memory){std::array<int,12> a; int k=0; for(auto p:t.dials())a[k++]=*p;same[a]++;}
    memory.clear();
    for(auto& [a,n]:same){Tower t;int k=0;for(auto p:t.dials())*p=a[k++];memory.insert(memory.end(),size_t(n),t);}
    Law next;
    if(law.sure||law.groups>0){
      next.sure=law.sure;
      next.groups=std::round(law.groups*1000.)/1000.;
      next.slack=std::round(law.slack*1000.)/1000.;
    }
    law=next;
    budget.seed=uint64_t(v.past.size()+1)+uint64_t(round)*104729+offset;
    if(v.hidden!=-1||v.moves||v.shuffles||v.undos)std::abort();
#if defined(SHEEP_ADAPTIVE) && SHEEP_ADAPTIVE >= 2
    enableAdaptive(v,kinds,budget,law,setting("ADAPT",ADAPT_ALL));
#endif
    Muse muse(v,budget.seed,budget.threads,&memory,law);
    const int guesses=round ? 64 : 32;
#if defined(SHEEP_ADAPTIVE) && SHEEP_ADAPTIVE >= 3
    const auto* net=models->pick(budget);
#else
    const auto* net=models;
#endif
    Plan result=think([&](const Law& now){return muse(guesses,now);},kinds,net,budget,law);
#ifndef PREVIOUS
    if(budget.blindMode)protectKnown(v,result);
#endif
    return result;
  }
};
struct Score {
  int n=0,steps=0,won=0,looks=0,blocked=0,bad=0,vis=0,review=0,change=0; uint64_t path=0,sims=0;double elapsed=0,mae=0,neat=0,real=0,blind=0;
  std::string line(int id) const{
    std::ostringstream out;out<<id<<','<<n<<','<<won<<','<<steps<<','<<looks<<','<<blocked<<','<<bad<<','<<path<<','<<sims<<','<<std::fixed<<std::setprecision(4)<<elapsed<<','<<mae/looks<<','<<neat/looks<<','<<real/looks<<','<<vis<<','<<blind/looks<<','<<review<<','<<change<<'\n';return out.str();
  }
};
#ifdef STATION
static Score one(Level L,int id,const Models* net,const Budget& budget){
  (void)id;
#else
static Score one(const std::string& dir,int id,const Models* net,const Budget& budget){
  Level L;std::ifstream in(dir+"/"+std::to_string(id)+".txt");Pos p;int t;
  while(in>>p.x>>p.y>>p.z>>t){L.b.pos.push_back(p); L.type.push_back(t);}
  if(!in.eof()||L.type.empty()||int(L.type.size())>MAXN) std::abort();
#endif
  L.b.build();State s=fresh(L); Score a; a.n=L.b.n; Client cli;
  // 先删掉暗牌标签再投影。几何真值只供模拟器计算遮挡，求解器只接收 View。
  Level publicBoard; publicBoard.b=L.b;
  std::array<int,MAXT> name{};name.fill(-1);int distinct=0;
  // 仅用于对两副原型局从头重复投影。正式配对集此项为 0。
  if(setting("REPEAT_REAL",0))cli.offset=uint64_t(id/2)*104729;
#ifdef STATION
  bool trace=false;
#else
  bool trace=getenv("TRACE");
#endif
  // s 中的图案用画面第一次见到的编号。未揭晓的图案保持 UNKNOWN。
  bool triple=false;
  const int mode=setting("REVIEW",1);
  while(a.steps<a.n){
    for(int i=0;i<a.n;i++)if(s.type[i]==UNKNOWN && L.b.visible(i,s.gone)>=SEEN){
      int& k=name[size_t(L.type[i])]; if(k==-1) k=distinct++;
      s.type[i]=k;
    }
    std::vector<int> ids;
    // 已点过的牌沿用它们在本局首次出现的编号。
    std::array<int,MAXT> hist{};
    publicBoard.type=s.type;
    View v=screen(publicBoard,s,ids);
    int used=0;
    for(int i=0;i<a.n;i++)if(s.gone[i]){
      int kind=s.type[i];if(kind<0)std::abort();
      if(v.pastType[size_t(used++)]!=kind)std::abort();
      hist[kind]++;
    }
    if(v.last>=0 && v.lastType!=v.pastType[size_t(v.last)])std::abort();
    for(int x:v.bar)--hist[x];
    if(v.cleared!=hist)std::abort();
    if(used!=a.steps||v.hidden!=-1||s.bar.size()>=CAP)std::abort();
    auto t0=Clock::now();
    const Client before=cli;
    Plan answer=cli.decide(v,net,budget,std::max(distinct,15));
    if(mode && ((triple && v.bar.size()>=3) || v.bar.size()==6) &&
       answer.c.size()>=2 && answer.line.size()==1 && answer.c[0].tile==answer.line[0] &&
       answer.c[0].runs>0 && answer.c[0].win<.50 && answer.c[0].value<.75 && answer.c[0].routeMoves<0 &&
       answer.c[1].runs*12>=answer.c[0].runs) {
      Budget extra=budget;extra.most=1; ++a.review;
      const int top=answer.line[0];
      extra.rollouts *= setting("MULTIPLIER",4);
      Client copy=before;
      auto check=copy.decide(v,net,extra,std::max(distinct,15),mode==2?0:1);
#ifdef STATION
      for(const auto& c:check.c)a.sims+=c.runs;
#endif
      if(!check.c.empty() && check.line.size()==1 && check.c[0].routeMoves<0 && check.c[0].runs && check.line[0]!=top){
        const int i=check.line[0];
        if(i<0 || size_t(i)>=v.lit.size() || !v.lit[size_t(i)]) std::abort();
        auto it=std::find_if(answer.c.begin(),answer.c.end(),[&](auto& c){return c.tile==i;});
        const auto old=std::find_if(check.c.begin(),check.c.end(),[&](auto& c){return c.tile==top;});
        if(it!=answer.c.end() && it->runs>0 && old!=check.c.end() && old->runs>0 &&
           check.c[0].win>=old->win+.025 && check.c[0].value>=old->value+.005 && check.c[0].runs+it->runs>=1.25*(old->runs+answer.c[0].runs)){
          answer.line={i};++a.change;
        }
      }
    }
    triple=false;
    a.elapsed+=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
    for(auto& c:answer.c)if(c.tile<0||needsItem(c))std::abort();
    for(double item:answer.item)if(item>=0)std::abort();
    a.looks++;a.mae+=std::abs(answer.left-(a.n-a.steps));a.neat+=answer.neat; a.real+=answer.real;
    a.vis=used+int(v.pos.size());
    for(auto& c:answer.c)a.sims+=c.runs;
    if(trace){
      printf("%d %d %d %.2f %.3f %d %d %zu",id,a.steps,a.n-a.steps,answer.left,answer.neat,answer.real,a.vis,s.bar.size());
      for(int i:answer.line)printf(" %d",i);printf("\n");
    }
    if(answer.c.empty()||answer.line.empty()){if(s.bar.size()!=CAP-1||!answer.c.empty())a.bad++;break;}
    bool end=false;
    int x=0;
    for(int tile:answer.line){
      if(tile<0||tile>=int(ids.size())){a.bad++;end=true;break;}
      int i=ids[size_t(tile)];
      if(s.type[i]<0||s.gone[i]||L.b.visible(i,s.gone)<1){
        a.blocked++;if(!x){a.bad++;end=true;}break;
      }
      if(!x&&!v.lit[tile]){a.bad++;end=true;break;}
      if(!v.lit[tile])a.blind++;
      a.path=a.path*0x9E3779B97F4A7C15ull+uint64_t(i+1);
      ++x;++a.steps;s.gone[i]=1;
      int n=int(s.bar.size());s.bar.push_back(0);
      bool hit=insertBar(s.bar.data(),n,s.type[i]);s.bar.resize(n);
      triple |= hit;
      s.last=hit?-1:i;
      if(n>=CAP){a.bad++;end=true;break;}
    }
    if(end)break;
  }
  a.won=a.steps==a.n&&s.bar.empty()&&!a.bad;
  return a;
}
#ifdef STATION
#include "../../benchmark/driver.hpp"
#else
int main(int argc,char** argv){
  if(argc!=6) return 2;
  auto net=std::make_unique<Models>();if(!net->load(argv[1]))return 3;
  Budget b;b.rollouts=atoi(argv[3]);b.hard=setting("HARD",10);b.millis=setting("MILLIS",0);b.most=setting("MOST",12);b.threads=setting("NT",1);
  std::vector<int> ids;std::ifstream input(argv[4]);int id;while(input>>id)ids.push_back(id);
  if(ids.empty())return 2;
  std::mutex mu;std::ofstream out(argv[5]);if(!out)return 4;
  out<<"case,n,win,steps,looks,blocked,invalid,path,rollouts,ms,mae,neat,real,seen,blind,review,change\n";
  share(setting("JOBS",4),int(ids.size()),[&](int k){const int which=ids[k];Score a=one(argv[2],which,net.get(),b);
    std::lock_guard<std::mutex> lock(mu);out<<a.line(which);out.flush();
  });
}
#endif

