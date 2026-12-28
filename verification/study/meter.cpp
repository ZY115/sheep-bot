// Approximate the client's burst boundaries on a completed judge path.
// Timing estimates are for screening, never a reported device benchmark.
// The real Player and simulated pixels are used in device.py.
#define STUDY_PATH_ONLY
#include "forensics.cpp"
#include <cmath>
struct Meter {
  int tray[MAXT]={},slot=0;
  int bursts=0,single=0,saturated=0,paired=0,serial=0,cuts=0;
  double now=0,waited=0,first=0,reaction=0,last=-10;
  std::vector<std::pair<int,double>> pending;
  void expire(){
    while(!pending.empty()&&pending.front().second<now+1.e-6)pending.erase(pending.begin());
  }
  bool room(int t,int extra=0){
    for(auto [k,until]:pending)if(k==t)return false;
    return slot+extra+3*int(pending.size())<6+(tray[t]==2);
  }
  void pause(double until){
    if(until>now){waited+=until-now;now=until;}
    expire();
  }
  void measure(const Level& l,const Path& path){
    auto suit=[&](int i){return l.type[path.moves[i].pick];};
    int n=int(path.moves.size());
    for(int start=0;start<n;){
      const auto& root=path.moves[start];
      if(root.part||root.slot!=slot)throw std::logic_error("stale path");
      const int end=start+root.plan;
      int j=start;
      while(j<end){
        expire();
        if(slot>=6&&j==start){pause(last+.75);++saturated;}
        while(!room(suit(j))){
          if(pending.empty())throw std::logic_error("impossible schedule");
          pause(pending.front().second+.024);
        }
        int p=j+1,chosen[MAXT]={};++chosen[suit(j)];
        while(p<end){
          int t=suit(p);
          if(!room(t,p-j)){
            if(pending.empty()&&slot+p-j+1==7&&p-j<=2&&chosen[t]==p-j&&tray[t]+chosen[t]==2)++p;
            break;
          }
          if(tray[t]+chosen[t]>=3)break;
          ++chosen[t];++p;
        }
        ++bursts;single+=p-j==1;cuts+=p<end;
        for(;j<p;++j){
          int t=suit(j);last=now;
          ++slot;
          if(++tray[t]==3){
            tray[t]=0;slot-=3;
            paired+=!pending.empty();
            pending.emplace_back(t,last+1.18);
          }
          if(slot>=CAP)throw std::logic_error("capacity");
          now+=j+1==p?.083:.111;expire();
        }
        // A plan boundary needs a newly observed board. Between bursts
        // in the same plan, confirmation of the departure can suffice.
        double response=p==end?.37:.31;
        reaction+=response;now+=response;
      }
      start=end;
    }
    pause(last+1.22);
  }
};
int main(int argc,char** argv){
  if(argc!=5||fs::exists(argv[3]))return 1;
  auto params=std::make_unique<PolicyInput>();params->load();
  std::vector<int> list;
  std::ifstream ids(argv[2]);int id;
  while(ids>>id)list.push_back(id);
  if(!ids.eof()||list.empty())return 2;
  std::ofstream log(argv[3]);
  log<<"case,n,win,steps,looks,path,bursts,single,paired,saturated,cuts,waited,reaction,seconds\n";
  std::mutex mutex;
  share(std::stoi(argv[4]),int(list.size()),[&](int j){
    int i=list[j];
    std::ifstream src(fs::path(argv[1])/(std::to_string(i)+".txt"));
    Level l;Pos p;int t;
    while(src>>p.x>>p.y>>p.z>>t){l.b.pos.push_back(p);l.type.push_back(t);}
    if(!src.eof()||l.type.empty())throw std::logic_error("board");
    l.b.build();
    auto path=play(l,*params);
    Meter m;m.measure(l,path);
    std::lock_guard<std::mutex> hold(mutex);
    log<<i<<','<<l.b.n<<','<<(int(path.moves.size())==l.b.n)<<','<<path.moves.size()<<','
       <<path.looks<<','<<path.fingerprint<<','<<m.bursts<<','<<m.single<<','<<m.paired<<','
       <<m.saturated<<','<<m.cuts<<','<<m.waited<<','<<m.reaction<<','<<m.now<<'\n';
  });
  log.close();
  return log?0:3;
}
