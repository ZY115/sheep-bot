// 校准检查。先从画面选一张，再用两种模型给新出现的图案报概率。
// 所有模型用同一张可点牌。真实图案只在点完后由裁判用于计分。
#include "previous.hpp"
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
  int bright=0,pile=0;
  double litLoss[3]{},litHits[3]{},pileLoss[3]{},pileHits[3]{};
  double loss[3]{},brier[3]{},top[3]{};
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
    bool inspect=!frames && step%3==0;
    Mass forecasts[3];
    if(inspect){
      forecasts[0]=prior(distinct);
      forecasts[1]=predict(v,x,distinct,BELIEF);
      Context c(v,std::max(15,distinct)+1);assert(c.distinct==distinct);forecasts[2]=frontier::predict(v,c,x,distinct);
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
      const bool exposed=game.b.visible(i,s.gone)==1;
      const bool fromPile=v.pile[x]>0;
      bright+=exposed;
      pile+=fromPile;
      for(int j=0;j<3;j++){
        const auto& f=forecasts[j];
        assert(f[t]>0 && f[t]<=1);
        const bool hit=std::max_element(f.begin(), f.end())-f.begin()==t;
        top[j]+=hit;
        if(exposed){litLoss[j]-=std::log(f[t]);litHits[j]+=hit;}
        if(fromPile){pileLoss[j]-=std::log(f[t]);pileHits[j]+=hit;}
        loss[j]-=std::log(f[t]);
        for(int k=0;k<=distinct;k++)brier[j]+=(f[k]-(k==t))*(f[k]-(k==t));
      }
    }
  }
  if(frames)return;
  log<<id<<','<<checks<<','<<reveals;
  for(int j=0;j<3;j++)log<<','<<loss[j]<<','<<brier[j]<<','<<top[j];
  log<<','<<bright<<','<<pile;
  for(int j=1;j<3;j++)log<<','<<litLoss[j]<<','<<litHits[j]<<','<<pileLoss[j]<<','<<pileHits[j];
  log<<'\n';log.flush();
}

int main(int argc,char** argv) {
  const bool frames=argc==5 && std::string(argv[4])=="--frames";
  if(argc!=4 && !frames)return 1;
  std::ifstream ids(argv[2]);std::ofstream out(argv[3]);
  if(!ids || !out)return 2;
  if(!frames)out<<"case,checks,reveals,uniform_log,uniform_brier,uniform_correct,previous_log,previous_brier,previous_correct,log,brier,correct,bright,pile,prev_lit_log,prev_lit_hit,prev_pile_log,prev_pile_hit,lit_log,lit_hit,pile_log,pile_hit\n"<<std::setprecision(12);
  int i;
  while(ids>>i)play(argv[1],i,out,frames);
  return !ids.eof() || !out;
}
