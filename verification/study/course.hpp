// A separate prior on synthetic hidden deals. Propose a full legal course
// without seeing the real board or a preferred root edge. Preserve EVERY known
// card and hidden inventory. Keep the original draw on any failure.
#pragma once
#include <fstream>
#include <unordered_map>
namespace course {
using namespace sheep;
inline int parameter(const char* key,int fallback){
  auto value=std::getenv(key);return value?std::stoi(value):fallback;
}
inline const int mixture=parameter("STUDY_ROUTE",0);
inline const int cap=parameter("STUDY_ROUTE_LIMIT",640);
inline const int start=parameter("STUDY_ROUTE_SLOT",0);
struct Counts {
  int trials=0,considered=0,unique=0,unsupported=0,failed=0,proved=0,modified=0,used=0;
  int64_t differences=0,hidden=0,steps=0;
};
struct Log {
  std::ofstream file;
  Counts current;
  void open(const std::string& prefix){
    file.open(prefix+".routes.csv");
    if(!file)throw std::runtime_error("output");
    file<<"after,round,view,count,eligible,unique,unsupported,failed,proved,modified,applied,different,hidden,steps\n";
  }
  void flush(int after,int round,uint64_t hash){
    auto& q=current;
    if(q.unique!=q.unsupported+q.failed+q.proved||q.used>q.considered||q.modified>q.proved)
      throw std::logic_error("course counts");
    file<<after<<','<<round<<','<<hash<<','<<q.trials<<','<<q.considered<<','<<q.unique<<','
        <<q.unsupported<<','<<q.failed<<','<<q.proved<<','<<q.modified<<','<<q.used<<','
        <<q.differences<<','<<q.hidden<<','<<q.steps<<'\n';
    current={};
  }
  void close(){file.close();if(!file)throw std::runtime_error("failed log");}
};
inline thread_local Log* log=nullptr;
struct Proposal {
  std::vector<int8_t> completion;
  int status=0;
  int different=0,steps=0;
};
struct Trail {
  int color[MAXN],height[MAXN],lock[MAXN],remaining[MAXT]{},held[MAXT]{};
  bool mutableTile[MAXN]{};
  int open[MAXN],sequence[MAXN],n=0,used=0,tray=0;
  const Board& b;
  explicit Trail(const Board& board):b(board){}
  // Construct one possible legal course. Normal drawn patterns are
  // preferred. Only when no group is ready can a still-free position
  // trade its color with a future free position, close in height first.
  bool construct(const Dealer& d,Sim& s,Rng& r,Proposal& out){
    int kinds=s.kinds;
    const auto& q=s.d;
    int total[MAXT]{};
    for(int t=0;t<kinds;++t)total[t]=held[t]=q.cnt[t];
    for(int i=0;i<b.n;++i){
      height[i]=b.height[i];
      lock[i]=q.blk[i];
      color[i]=q.type[i];
      if(!d.g.s.gone[i]){
        if(color[i]<0||color[i]>=kinds)throw std::logic_error("color range");
        ++total[color[i]];
        if(!lock[i])open[n++]=i;
      }
    }
    for(int t=0;t<kinds;++t)if(total[t]%3){out.status=-2;return false;}
    for(int i:d.hid){mutableTile[i]=true;++remaining[color[i]];}
    if(n!=q.nopen)throw std::logic_error("open count");
    tray=q.slot;
    while(n){
      int available[MAXT]{},fixed[MAXT]{},flex=0;
      for(int j=0;j<n;++j){
        int i=open[j],t=color[i];
        ++available[t];
        if(mutableTile[i])++flex;else ++fixed[t];
      }
      int ready=0;
      for(int t=0;t<kinds;++t)ready+=held[t]+available[t]>=3&&3-held[t]<=CAP-tray;
      int pick=-1,want=-1,grade=-100000;
      if(!ready&&flex){
        // Select the least disruptive missing piece. It has to be movable.
        for(int t=0;t<kinds;++t){
          int need=3-held[t]-fixed[t];
          if(need<1||need>flex||need>remaining[t]||3-held[t]>CAP-tray)continue;
          int rank=300*held[t]+70*fixed[t]+r.below(53);
          if(rank>grade)grade=rank,want=t;
        }
      }
      grade=-100000;
      for(int j=0;j<n;++j){
        int i=open[j];
        if(want>=0&&!mutableTile[i])continue;
        int t=want<0?color[i]:want;
        if(tray>=CAP-1&&held[t]!=2)continue;
        int gain=0;
        for(int k:b.under[i])gain+=lock[k]==1;
        bool complete=held[t]+available[t]>=3&&3-held[t]<=CAP-tray;
        int rank=2000*(held[t]==2)+900*complete+100*held[t]+35*available[t]+
                 5*height[i]+23*gain+10*(color[i]==t)+r.below(73);
        if(rank>grade)grade=rank,pick=j;
      }
      if(pick<0)return false;
      int i=open[pick];
      if(want>=0&&color[i]!=want){
        int donor=-1,loss=100000;
        for(int j:d.hid)if(mutableTile[j]&&color[j]==want){
          int gap=10*std::abs(height[i]-height[j])+4*(lock[j]==0)+r.below(9);
          if(gap<loss)loss=gap,donor=j;
        }
        if(donor<0)throw std::logic_error("missing donor");
        std::swap(color[i],color[donor]);
      }
      int t=color[i];
      if(mutableTile[i]){--remaining[t];mutableTile[i]=false;}
      open[pick]=open[--n];sequence[used++]=i;
      ++tray;
      if(++held[t]==3)held[t]=0,tray-=3;
      if(tray>=CAP)throw std::logic_error("overflow");
      for(int j:b.under[i])if(!--lock[j])open[n++]=j;
    }
    if(tray||used!=q.left)return false;
    // Verify availability, count conservation and clear with the actual
    // simulator, then restore its pre-search state before offering a deal.
    int diff[MAXT]{};
    out.completion.reserve(d.hid.size());
    auto saved=s.d;
    for(int i:d.hid){
      if(d.g.s.type[i]!=UNKNOWN||d.g.s.gone[i])throw std::logic_error("revealed card");
      --diff[s.d.type[i]];++diff[color[i]];
      out.different+=s.d.type[i]!=color[i];
      out.completion.push_back(int8_t(color[i]));
      s.d.type[i]=int8_t(color[i]);
    }
    for(int v:diff)if(v)throw std::logic_error("nonconservation");
    for(int j=0;j<used;++j){
      int i=sequence[j];
      if(s.d.where[i]<0||s.d.blk[i]||!s.dryStep(i))throw std::logic_error("invalid route");
    }
    if(!s.done()||s.d.slot)throw std::logic_error("unresolved");
    s.d=saved;out.steps=used;out.status=1;return true;
  }
};
struct Pool {
  std::unordered_map<int,Proposal> prepared;
  Counts audit;
  uint64_t key;
  bool enabled;
  Pool(uint64_t seed,bool root,int threads):key(seed),enabled(root){
    if(mixture<0||mixture>100||cap<1||cap>MAXN||start<0||start>6||threads!=1)
      throw std::logic_error("bad course config");
  }
  // k is the actual paired draw rank (the same one used to seed Dealer).
  // Never depend on candidate, action, win frequency, case id or true labels.
  void sample(const Dealer& d,Sim& s,int k){
    if(!enabled)return;
    ++audit.trials;
    if(!mixture||s.d.left>cap||s.d.slot<start||d.hid.empty())return;
    ++audit.considered;
    Rng r(0x8f3518c4b7ull+key*1000003ull+uint64_t(k));
    if(r.below(100)>=mixture)return;
    auto [it,inserted]=prepared.try_emplace(k);
    auto& item=it->second;
    if(inserted){
      ++audit.unique;
      if(d.slow||s.d.moves||s.d.shuffles||s.d.undos||s.d.nout||s.d.held>=0)++audit.unsupported;
      else {
        Trail trail(d.g.b);
        if(trail.construct(d,s,r,item)){
          ++audit.proved;
          audit.modified+=item.different>0;
          audit.differences+=item.different;
          audit.hidden+=d.hid.size();
          audit.steps+=item.steps;
        }else if(item.status==-2)++audit.unsupported;
        else ++audit.failed;
      }
    }
    if(item.status!=1)return;
    if(item.completion.size()!=d.hid.size())throw std::logic_error("draw id mismatch");
    ++audit.used;
    for(size_t j=0;j<d.hid.size();++j)s.d.type[d.hid[j]]=item.completion[j];
  }
  ~Pool(){
    if(enabled&&log)log->current=audit;
  }
};
} // namespace course
