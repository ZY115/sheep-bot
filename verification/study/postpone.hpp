// The order of two independent, already legal actions changes the observation
// *between* them. If the first action would cash a pair without exposing any
// cards, look below the other one before choosing which third copy to use.
#pragma once
namespace sheep::postpone {
struct Choice {
  int first=-1,kind=-1,mode=0;
  int count[MAXT]{};
  std::vector<int> type;
  std::vector<int> impact;
  static inline const int config=variations::get("STUDY_DELAY",0);

  void save(const std::vector<Guess>& guesses,const Candidate& best,
            const Budget& budget,bool route){
    if(!config||!budget.blindMode||budget.afterItem||budget.most<2||route||
       best.tile<0||best.routeMoves>=0||guesses.empty())return;
    auto& g=guesses.front();
    auto& s=g.s;
    if(s.mixed||s.shuffles||s.moves||s.undos||s.held>=0||
       s.bar.size()>=CAP-1||s.bar.size()<2||size_t(best.tile)>=g.lit.size()||
       std::any_of(s.out.begin(),s.out.end(),[](int n){return n!=0;}))return;
    for(int t:s.bar)++count[t];
    const int t=s.type[best.tile];
    if(t<0||count[t]!=2)return;
    const int n=int(g.lit.size());
    int empty=0;
    for(const auto& x:guesses){
      if(int(x.lit.size())!=n||best.tile>=x.b.n||x.s.type[best.tile]!=t)return;
      empty+=x.b.under[best.tile].empty();
    }
    if(config==1 && empty<int(guesses.size()))return;
    if(config==2 && empty*4<3*int(guesses.size()))return;
    first=best.tile;kind=t;mode=config;
    type.resize(n,-1);impact.resize(n);
    for(int i=0;i<n;++i)if(g.lit[i]&&s.type[i]>=0){
      type[i]=s.type[i];
      for(auto& x:guesses)for(int u:x.b.under[i]){
        if(x.s.type[u]==UNKNOWN)impact[i]|=1;
        if(x.s.type[u]==t)impact[i]|=2;
      }
    }
  }
  bool eligible(int b) const{
    return b>=0&&b<int(type.size())&&type[b]>=0&&count[type[b]]!=2&&impact[b];
  }
  bool revise(std::vector<int>& line)const{
    if(first<0||line.size()<2)return false;
    // Retain the solver's continuation, stop for a new observation. When
    // it already put the capture last, drop that commitment from the batch.
    auto it=std::find(line.begin(),line.end(),first);
    if(it==line.end())return false;
    int other=line.front()==first?line[1]:line[0];
    if(!eligible(other))return false;
    if(mode==3&&line.front()==first)return false;
    if(mode==4&&!(impact[other]&2))return false;
    line={other};
    return true;
  }
};
} // namespace sheep::postpone
