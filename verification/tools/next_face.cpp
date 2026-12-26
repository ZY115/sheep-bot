// 校准检查。先从画面选一张，再用两种模型给新出现的图案报概率。
// 所有模型用同一张可点牌。真实图案只在点完后由裁判用于计分。
#include <cassert>
#include <fstream>
#include <iomanip>
#include <numeric>
#include "screen.hpp"
#include "tree.hpp"
using namespace sheep;

using Mass = std::array<double,MAXT+1>;
static Mass prior(int seen) {
  // 最后一类是本局从没见过的图案，给它留出少量概率。
  const int n=std::max(15,seen)+1;
  Mass p{};
  for(int k=0;k<seen;k++)p[k]=1./n;
  p[seen]=double(n-seen)/n;
  return p;
}

// 走法独立于两个被检验的模型。只利用槽、亮牌和可见的遮挡。
static int pick(const View& v) {
  std::array<int,MAXT> bar{},free{};
  for(int t:v.bar)++bar[t];
  for(size_t i=0;i<v.type.size();i++)if(v.lit[i])++free[v.type[i]];
  int best=-1,score=-1;
  for(size_t i=0;i<v.type.size();i++)if(v.lit[i]) {
    const int t=v.type[i];
    if(v.bar.size()>=CAP-1 && bar[t]<2)continue;
    int q=2000*(bar[t]==2) + 250*(bar[t]+free[t]>=3) + 60*bar[t] + 8*std::min(free[t],3);
    for(size_t j=0;j<v.pos.size();j++)
      if(!v.lit[j] && Board::overlap(v.pos[i],v.pos[j]))q+=7;
    q+=std::min(8,v.pile[i]);
    if(q>score)score=q,best=int(i);
  }
  return best;
}

static Mass predict(const View& v,int x,int distinct,int mask){
  const int types=std::max(15,distinct);
  Budget bud;bud.rollouts=1;bud.seed=v.past.size()+1;
  Law law;enableAdaptive(v,types,bud,law,mask);
  assert(bud.blindMode && !v.moves && !v.shuffles && !v.undos && v.hidden<0);
  std::vector<Tower> current;
  Muse muse(v,bud.seed,1,&current,law);
  auto gs=Blind::infer([&](const Law& now){return muse(32,now);},types,law,bud);
  assert(!law.sure && !bud.real && !gs.empty());
  if(bud.adapt & BELIEF)bud.ruled=.66;
  const auto p=policyFor(bud);
  std::vector<Dealer> table;
  // 直接复用搜索用的抽样器。这里不用它选动作，也不把未知图案输入评分器。
  search(gs,types,p,nullptr,bud,true,0.,nullptr,&table);
  auto mass=prior(distinct);
  for(double& z:mass)z*=8.;
  for(size_t j=0;j<table.size();j++){
    const auto& d=table[j];
    if(!bare(d.g,x))continue;
    Sim sim(d.g.b,p);
    for(int k=0;k<8;k++){
      Rng r(1160081*bud.seed+101*j+k);
      d.deal(sim,r);
      if(sim.d.where[x]<0 || sim.d.where[x]>=sim.d.nopen)continue;
      std::array<int16_t,MAXT> before;
      std::copy_n(sim.d.uns,MAXT,before.begin());
      sim.step(x);
      for(int t=0;t<sim.kinds;t++){
        int n=before[t]-sim.d.uns[t];assert(n>=0);
        mass[std::min(t,distinct)]+=n;
      }
    }
  }
  const double total=std::accumulate(mass.begin(),mass.end(),0.);
  for(double& z:mass)z/=total;
  return mass;
}

// 供 Python 接口计时的同一批可见信息。只序列化 View 中的公开字段。
static void record(std::ostream& log,int id,int types,const View& v){
  assert(v.hidden==-1 && !v.moves && !v.shuffles && !v.undos && v.held<0);
  log<<id<<' '<<types<<' '<<v.bar.size();
  for(int t:v.bar)log<<' '<<t;
  for(int t=0;t<types;t++)log<<' '<<v.cleared[t];
  log<<' '<<v.pos.size();
  for(size_t i=0;i<v.pos.size();++i){
    const auto& p=v.pos[i];
    log<<' '<<p.x<<' '<<p.y<<' '<<p.z<<' '<<v.type[i]<<' '<<v.pile[i]<<' '<<int(v.lit[i]);
  }
  log<<' '<<v.past.size();
  for(size_t i=0;i<v.past.size();++i){
    const auto& p=v.past[i];
    log<<' '<<p.x<<' '<<p.y<<' '<<p.z<<' '<<v.pastType[i];
  }
  log<<' '<<v.last<<' '<<v.lastType<<' '<<v.fog.size();
  for(const auto& f:v.fog)log<<' '<<f[0]<<' '<<f[1];
  log<<'\n';
}

static void play(const std::string& directory,int id,std::ostream& log,bool frames){
  std::ifstream in(directory+"/"+std::to_string(id)+".txt");Level game;Pos q;int label;
  while(in>>q.x>>q.y>>q.z>>label) {
    assert(label>=0 && label<MAXT);
    game.b.pos.push_back(q);game.type.push_back(label);
  }
  assert(in.eof() && !game.type.empty());
  game.b.build();State s=fresh(game);Level publicBoard=game;
  std::array<int,MAXT> name; name.fill(-1);
  int distinct=0,checks=0,reveals=0;
  double loss[3]{},brier[3]{};
  const int n=game.b.n;
  for(int step=0;step<n;step++){
    for(int i=0;i<n;i++)if(s.type[i]==UNKNOWN && game.b.visible(i,s.gone)>=SEEN) {
      int& next=name[game.type[i]];
      if(next<0)next=distinct++;
      s.type[i]=next;
    }
    publicBoard.type=s.type;
    std::vector<int> index;
    const View v=screen(publicBoard,s,index);
    int x=pick(v);
    if(x<0)break;
    assert(v.lit[x]);
    if(frames && step%32==0)record(log,id,std::max(15,distinct),v);
    bool inspect=!frames && step%5==0;
    Mass forecasts[3];
    if(inspect){
      forecasts[0]=prior(distinct);
      forecasts[1]=predict(v,x,distinct,0);
      forecasts[2]=predict(v,x,distinct,BELIEF);
      ++checks;
    }
    int gone=index[x], slots=int(s.bar.size());
    assert(game.b.visible(gone,s.gone)==1 && !s.gone[gone]);
    s.gone[gone]=1;s.bar.push_back(0);
    bool triple=insertBar(s.bar.data(),slots,s.type[gone]);s.bar.resize(slots);
    s.last=triple?-1:gone;
    assert(slots<CAP);
    if(!inspect)continue;
    for(int i=0;i<n;i++)if(s.type[i]==UNKNOWN && game.b.visible(i,s.gone)>=SEEN){
      int t=name[game.type[i]];if(t<0)t=distinct;
      ++reveals;
      for(int j=0;j<3;j++){
        const auto& f=forecasts[j];
        assert(f[t]>0 && f[t]<=1);
        loss[j]-=std::log(f[t]);
        for(int k=0;k<=distinct;k++)brier[j]+=(f[k]-(k==t))*(f[k]-(k==t));
      }
    }
  }
  if(frames)return;
  log<<id<<','<<checks<<','<<reveals;
  for(int j=0;j<3;j++)log<<','<<loss[j]<<','<<brier[j];
  log<<'\n';log.flush();
}

int main(int argc,char** argv) {
  const bool frames=argc==5 && std::string(argv[4])=="--frames";
  if(argc!=4 && !frames)return 1;
  std::ifstream ids(argv[2]);std::ofstream out(argv[3]);
  if(!ids || !out)return 2;
  if(!frames)out<<"case,checks,reveals,uniform_log,uniform_brier,flat_log,flat_brier,cold_log,cold_brier\n"<<std::setprecision(12);
  int i;
  while(ids>>i)play(argv[1],i,out,frames);
  return !ids.eof() || !out;
}
