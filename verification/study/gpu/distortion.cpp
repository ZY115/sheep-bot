// Build a *training-only* paired corpus. One member is a synthetic geometry
// teacher, the other uses only a View. Never load a benchmark or live game.
#include "screen.hpp"
#include "belief.hpp"
#include "skyline.hpp"
#include "diverse.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace sheep;
namespace {
#ifdef LANE_TACTICAL
constexpr int columns=lane::Features+lane::ProofFeatures;
#else
constexpr int columns=lane::Features;
#endif
struct Item {
  _Float16 X[columns],Y[lane::Whole];
};
static_assert(sizeof(Item)==2*(columns+lane::Whole));
struct Record {
  int game,step,actions,worlds;
};
struct Corpus {
  std::vector<Item> options;
  std::vector<Record> states;
  int missed=0,bad=0,win=0,prompt=0;
};
int seen(const State& state,const Level& board,std::array<int,MAXT>& name,int& count,State& local){
  local=state;
  auto label=[&](int t){
    int& mapped=name[t];
    if(mapped<0)mapped=count++;
    return mapped;
  };
  for(int i=0;i<board.b.n;++i)if(state.type[i]>=0)local.type[i]=label(state.type[i]);
  for(auto& t:local.bar)t=label(t);
  return std::max(count,15);
}
void game(Corpus& pack,const lane::Player& policy,int id,uint64_t seed,int spacing,int many,int drive){
  Rng rng(seed+id);
  Level l=practice::diversified(rng),publicBoard;
  publicBoard.b=l.b;
  auto s=fresh(l);
  std::array<int,MAXT> name{};name.fill(-1);
  const auto params=Policy::tuned();
  std::vector<int8_t> hidden(l.type.begin(),l.type.end());
  Sim truth(l.b,params);
  std::vector<Tower> memory;
  int distinct=0;
  Rng noise(seed+id+65432117);
  int offset=noise.below(spacing);
  for(int step=0;step<l.b.n;++step){
    look(l,s);
    truth.load(s,hidden);truth.kinds=l.types;
    lane::Input teacher;
    if(!teacher.prepare(truth,true))return;
    int action=-1;
    if(step%spacing==offset){
      State local;
      int types=seen(s,l,name,distinct,local);
      publicBoard.type=local.type;
      std::vector<int> ids,options;
      auto v=screen(publicBoard,local,ids);
      int bar[MAXT]={};
      for(int t:v.bar)++bar[t];
      for(int j=0;j<int(ids.size());++j)
        if(v.lit[j]&&(v.bar.size()<6||bar[v.type[j]]==2))options.push_back(j);
      if(options.empty()){++pack.bad;return;}
      if(options.size()==1)action=ids[options[0]];
      else{
        std::vector<lane::Moments> rows;
        auto observe=[&]{
          if(!many){
            lane::Skyline cards;
            if(!cards.read(v,types)||!cards.extract(v,options,rows))return false;
            if constexpr(columns>lane::Features){
              for(size_t j=0;j<options.size();++j)
                lane::prospects(cards.q,cards.option[options[j]],rows[j].proof);
            }
            return true;
          }
          Muse estimate(v,step+1,1,&memory);
          return lane::collect(estimate(many),v,types,options,many,rows);
        };
        if(!observe())++pack.missed;
        else{
          ++pack.prompt;
          float top=-1e20f;
          int choice=-1;
          pack.states.push_back({id,step,int(options.size()),rows[0].count});
          for(int j=0;j<int(options.size());++j){
            int tile=ids[options[j]];
            float x[lane::Whole];
            if(!teacher.features(truth,tile,x,true))std::abort();
            const float* obs=rows[j].sum;
            for(int k=16;k<=26;++k)if(std::abs(x[k]-obs[k])>.0001){++pack.bad;break;}
            auto& rec=pack.options.emplace_back();
            for(int k=0;k<lane::Features;++k)rec.X[k]=_Float16(obs[k]);
            for(int k=lane::Features;k<columns;++k)rec.X[k]=_Float16(rows[j].proof[k-lane::Features]);
            for(int k=0;k<lane::Whole;++k)rec.Y[k]=_Float16(x[k]);
            if(drive){
              float score=policy.evaluate(obs);
              if(score>top)choice=tile,top=score;
            }
          }
          if(drive==100||(drive&&noise.below(100)<drive))action=choice;
        }
      }
    }
    if(action<0)action=lane::greedy(policy,truth,nullptr,true);
    if(action<0||s.type[action]<0||s.gone[action]||l.b.visible(action,s.gone)<1)std::abort();
    s.gone[action]=1;
    int n=int(s.bar.size());s.bar.push_back(0);
    bool hit=insertBar(s.bar.data(),n,s.type[action]);s.bar.resize(n);
    s.last=hit?-1:action;
    if(n>=CAP)std::abort();
  }
  pack.win=s.bar.empty();
}
}
int main(int argc,char**argv){
  if(argc!=9)return 1;
  std::string base=argv[1];
  int n=std::stoi(argv[2]),jobs=std::stoi(argv[4]),spacing=std::stoi(argv[5]),
      many=std::stoi(argv[6]),drive=std::stoi(argv[7]);
  uint64_t seed=std::stoull(argv[3]);
  lane::Player actor{};
  if(columns>lane::Features&&many)return 2;
  if(n<1||jobs<1||jobs>32||spacing<1||many<0||many>32||drive<0||drive>100||
     !actor.load(argv[8])||actor.context||std::filesystem::exists(base+".states")||
     std::filesystem::exists(base+".options"))return 2;
  std::ofstream states(base+".states",std::ios::binary),options(base+".options",std::ios::binary);
  long long choices=0,samples=0,bad=0,missing=0,wins=0;
  auto t0=std::chrono::steady_clock::now();
  for(int first=0;first<n;first+=64){
    int k=std::min(64,n-first);
    std::vector<Corpus> chunk(k);
    share(jobs,k,[&](int j){game(chunk[j],actor,first+j,seed,spacing,many,drive);});
    for(auto& c:chunk){
      choices+=c.options.size();samples+=c.states.size();missing+=c.missed;bad+=c.bad;wins+=c.win;
      states.write(reinterpret_cast<char*>(c.states.data()),sizeof(Record)*c.states.size());
      options.write(reinterpret_cast<char*>(c.options.data()),sizeof(Item)*c.options.size());
    }
    if(first+k==n||(first+k)%512==0){
      states.flush();options.flush();
      std::cout<<first+k<<" games, "<<wins<<" training clears, "<<samples<<" states, "<<choices
               <<" candidates, "<<missing<<" incomplete, "<<bad<<" divergent counts, seconds "
               <<std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()<<std::endl;
    }
    if(!states||!options)return 3;
  }
  return 0;
}
