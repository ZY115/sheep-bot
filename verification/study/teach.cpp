// Train only on fresh practice deals. Never supply a real level or manifest.
// The observer updates ONLY after a played action, never from its alternatives.
#include "screen.hpp"
#include "frontier.hpp"
#include "gpu/observed.hpp"
#include "gpu/diverse.hpp"
#include "gpu/symbols.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
namespace learn {
using namespace anticipate;
namespace fs=std::filesystem;
struct Target {
  int16_t fresh=0,bright=0;
  _Float16 data[Symbols::Width];
};
struct Case {
  int32_t game,step,k,pile,slot,active,pairs,choice;
};
static_assert(sizeof(Target)==260&&sizeof(Case)==32);
struct Batch{
  std::vector<Target> labels;
  std::vector<Case> examples;
  int steps=0,won=0,faces=0,bright=0,piles=0;
};
struct Collector {
  const lane::PolicyInput& policy;
  Level real,display;
  State s;
  std::array<int,MAXT> name;
  int known=0;
  std::vector<int> ids;
  Belief belief;
  Collector(const lane::PolicyInput& player,Rng& random):policy(player),real(practice::diversified(random)){
    display.b=real.b;s=fresh(real);name.fill(-1);
  }
  View observe(){
    for(int j=0;j<real.b.n;++j)if(s.type[j]==UNKNOWN&&real.b.visible(j,s.gone)>=SEEN){
      int& t=name[real.type[j]];
      if(t<0)t=known++;
      s.type[j]=t;
    }
    display.type=s.type;
    return screen(display,s,ids);
  }
  void play(int game,int rate,int branch,Rng& random,Batch& out){
    for(int step=0;step<real.b.n;++step){
      auto v=observe();
      std::vector<Candidate> choices;
      if(!policy.flow.rank(v,std::max(15,known),policy,choices)){
        if(v.bar.size()!=CAP-1)throw std::logic_error("illegal stop");
        return;
      }
      lane::Skyline g;
      if(!g.read(v,std::max(15,known)))throw std::logic_error("observation");
      const int x=choices.front().tile;
      Context c(v,std::max(15,known)+1);
      if(c.distinct!=known)throw std::logic_error("missing label");
      auto forecast=[&](int i){return belief.before(v,c,g,i,frontier::predict(v,c,i,known));};
      auto current=forecast(x);
      // Oversample scarce, high-pressure openings. Sampling probabilities
      // depend only on the pre-action observation and an independent coin.
      bool keep=random.below(100)<rate;
      if(v.pile[x]>0||g.q.slot>=4)keep|=random.below(100)<rate;
      std::vector<int> save;
      if(keep)save.push_back(x);
      if(choices.size()>1&&random.below(100)<branch){
        int i=1+random.below(int(choices.size())-1);
        save.push_back(choices[i].tile);
      }
      if(g.q.pairs&&g.q.slot>=3&&g.q.slot<=5&&!g.q.hit&&random.below(100)<branch){
        for(auto& a:choices)if(v.pile[a.tile]>0&&std::find(save.begin(),save.end(),a.tile)==save.end())
          save.push_back(a.tile);
      }
      std::vector<size_t> offsets;
      for(int i:save){
        auto f=i==x?current:forecast(i);
        Symbols rows;rows.fill(v,c,g,i,f);
        offsets.push_back(out.labels.size());
        out.examples.push_back({game,step,known+1,v.pile[i],g.q.slot,i==x,f.held,i});
        out.piles+=v.pile[i]>0;
        for(auto& r:rows.rows){
          auto& dest=out.labels.emplace_back();
          for(int u=0;u<Symbols::Width;++u)dest.data[u]=_Float16(r[u]);
        }
      }
      // A judge attaches labels only after every feature has been frozen.
      auto outcomes=[&](int i,auto action){
        int gone=ids[i];
        if(!v.lit[i]||s.gone[gone]||real.b.visible(gone,s.gone)!=1)throw std::logic_error("illegal");
        s.gone[gone]=1;
        for(int j=0;j<real.b.n;++j)if(s.type[j]==UNKNOWN){
          double seen=real.b.visible(j,s.gone);
          if(seen<SEEN)continue;
          int t=name[real.type[j]];
          action(t<0?known:t,seen==1.);
        }
        s.gone[gone]=0;
      };
      for(size_t j=0;j<save.size();++j)outcomes(save[j],[&](int t,bool bright){
        auto& y=out.labels[offsets[j]+t];++y.fresh;y.bright+=bright;
        ++out.faces;out.bright+=bright;
      });
      // All observations below are from the teacher's single actual tap.
      std::vector<int> feedback;
      outcomes(x,[&](int t,bool){feedback.push_back(t);});
      int gone=ids[x],slots=g.q.slot;
      s.gone[gone]=1;s.bar.push_back(0);
      bool hit=insertBar(s.bar.data(),slots,s.type[gone]);s.bar.resize(slots);
      if(slots>=CAP)throw std::logic_error("overflow");
      s.last=hit?-1:gone;
      for(int t:feedback)belief.learn(current,t);
      ++out.steps;
    }
    if(!s.bar.empty())throw std::logic_error("remaining tray");
    out.won=1;
  }
};
}
int main(int argc,char** argv){
  using namespace learn;
  if(argc!=7){std::cerr<<"new_folder games seed workers percent_active percent_other\n";return 2;}
  int n=std::stoi(argv[2]),workers=std::stoi(argv[4]),rate=std::stoi(argv[5]),branch=std::stoi(argv[6]);
  const uint64_t seed=std::stoull(argv[3]);
  fs::path folder=argv[1];
  if(n<1||workers<1||workers>32||rate<1||rate>100||branch<0||branch>100)return 3;
  auto teacher=std::make_unique<lane::PolicyInput>();teacher->load();
  if(!fs::create_directories(folder))return 4;
  std::ofstream rows(folder/"rows",std::ios::binary),idx(folder/"index",std::ios::binary),log(folder/"cases.csv");
  log<<"case,seed,steps,win,examples,rows,faces,bright,piles\n";
  int64_t total=0,won=0,examples=0,faces=0,lit=0;
  for(int block=0;block<n;block+=64){
    int m=std::min(n-block,64);
    std::vector<Batch> results(m);
    share(workers,m,[&](int j){
      Rng r(seed+block+j),draw(seed+block+j+47379217);
      Collector a(*teacher,r);a.play(block+j,rate,branch,draw,results[j]);
    });
    for(int j=0;j<m;++j){
      auto& q=results[j];
      rows.write(reinterpret_cast<const char*>(q.labels.data()),q.labels.size()*sizeof(Target));
      idx.write(reinterpret_cast<const char*>(q.examples.data()),q.examples.size()*sizeof(Case));
      log<<block+j<<','<<seed+block+j<<','<<q.steps<<','<<q.won<<','<<q.examples.size()<<','
         <<q.labels.size()<<','<<q.faces<<','<<q.bright<<','<<q.piles<<'\n';
      total+=q.steps;won+=q.won;examples+=q.examples.size();faces+=q.faces;lit+=q.bright;
    }
    if(!block||(block+m)%512==0||block+m==n){
      rows.flush();idx.flush();log.flush();
      if(!rows||!idx||!log)return 5;
      std::cout<<block+m<<" games "<<won<<" won "<<total<<" steps "<<examples<<" samples "
               <<faces<<" new "<<lit<<" bright"<<std::endl;
    }
  }
  rows.close();idx.close();log.close();return rows&&idx&&log?0:6;
}
