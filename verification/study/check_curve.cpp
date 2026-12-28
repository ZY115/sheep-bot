// Exhaustive public schedules. No closure unions, no inference of material
// other than traversing the given immediate blockers one tap at a time.
#include "screen.hpp"
#include "gpu/continuity.hpp"
#include <iostream>
#include <random>

using lane::ClearanceCurve;
using lane::Frontier;
using Vector=ClearanceCurve::Vector;
struct Direct {
  int n,limit;
  unsigned edges[16]{};
  int bar[7]{},type[16]{};
  std::vector<Vector> memo;
  std::vector<bool> seen;
  Vector search(unsigned m,int tray,int c){
    if(seen[m])return memo[m];
    seen[m]=true;
    Vector result{};
    result[c]=7-tray;
    if(c<limit){
      for(int i=0;i<n;i++){
        if(!(m>>i&1) && !(edges[i]&~m)){
          int& current=bar[type[i]];
          if(tray==6&&current<2)continue;
          int old=current;
          current=(current+1)%3;
          auto next=search(m|(1u<<i),tray+1-(old==2?3:0),c+(old==2));
          current=old;
          for(int k=c;k<=limit;k++)result[k]=std::max(result[k],next[k]);
        }
      }
    }
    return memo[m]=result;
  }
  Vector query(int i,int slots){
    if(edges[i]||(slots==6&&bar[type[i]]!=2))return {};
    int& current=bar[type[i]];
    int old=current;
    current=(old+1)%3;
    auto out=search(1u<<i,slots+1-(old==2?3:0),old==2);
    current=old;
    return out;
  }
};

int main(int argc,char** argv){
  std::mt19937 gen(215721163);
  int count=argc>1?std::stoi(argv[1]):40000;
  if(count<1||count>2000000)return 2;
  long long legal=0,illegal=0,coordinates=0,policies=0,adopted=0,limited=0;
  for(int trial=0;trial<count;trial++){
    Direct brute;
    Frontier g;
    ClearanceCurve solver;
    solver.horizon=brute.limit=2+gen()%4;solver.left=1<<20;
    g.size=brute.n=2+gen()%12;
    const int kinds=3+gen()%5,occupied=trial%2?gen()%7:5+gen()%2;
    while(g.occupied<occupied){
      int t=gen()%kinds;
      if(g.bar[t]==2)continue;
      ++g.bar[t];++brute.bar[t];++g.occupied;
    }
    for(int i=0;i<g.size;i++){
      brute.type[i]=gen()%kinds;
      if(trial%4!=3)for(int j=0;j<i;j++)if(gen()%7==0)brute.edges[i]|=1u<<j;
      g.add(i,brute.type[i],brute.edges[i]);
    }
    brute.memo.resize(1u<<g.size);
    brute.seen.resize(brute.memo.size());
    std::vector<Vector> values;
    for(int i=0;i<g.size;i++){
      auto got=solver.first(g,i);
      auto ref=brute.query(i,occupied);
      if(solver.cutoff||got!=ref)throw std::logic_error("profile "+std::to_string(trial)+" / "+std::to_string(i));
      values.push_back(got);
      if(ref==Vector{})++illegal;
      else {++legal;coordinates+=solver.horizon;}
      if(i==0){
        ClearanceCurve tiny;tiny.horizon=solver.horizon;tiny.left=1;
        auto shortened=tiny.first(g,i);
        if(tiny.cutoff){
          ++limited;
          if(shortened!=Vector{})throw std::logic_error("partial result");
        }else if(shortened!=ref)throw std::logic_error("unsound early termination");
      }
    }
    for(int i=0;i<g.size;i++)if(!brute.edges[i]&&brute.bar[brute.type[i]]==2)
      for(int j=0;j<g.size;j++)if(i!=j&&values[j][1]){
        lane::KeepRoom rule;rule.depth=solver.horizon;
        for(int gap=0;gap<=1;gap++)for(int minimum=1;minimum<=2;minimum++){
          rule.minimum=minimum;rule.gap=gap;
          bool accepted=rule.compare(values[i],values[j]);
          bool ref=values[j][minimum]!=0;
          for(int d=1;d<=solver.horizon;d++){
            if(!values[i][d])continue;
            int bound=std::max(1,int(values[i][d])-(d==1?1:gap));
            if(values[j][d]<bound)ref=false;
          }
          if(accepted!=ref)throw std::logic_error("decision");
          policies++;adopted+=accepted;
        }
      }
  }
  Frontier edge;
  edge.size=64;edge.bar[0]=2;edge.occupied=2;
  for(int j=0;j<64;j++)edge.add(j,j%3,0,j==63);
  ClearanceCurve test;test.horizon=3;test.left=100;
  if(test.first(edge,0)!=Vector{}||test.first(edge,63)[1]!=7)
    throw std::logic_error("64th bit");
  std::cout<<count<<" DAGs, "<<legal<<" legal actions, "<<illegal<<" invalid, "
           <<coordinates<<" coordinates, "<<policies<<" comparisons, "<<adopted
           <<" permitted, "<<limited<<" incomplete queries dropped\n";
}
