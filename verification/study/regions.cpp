// Full-information postmortem only. A path projected to a set of colours
// must be legal when all other colours disappear. A witness can be composed
// in topological order if the first component tolerates the outstanding tray.
#define CERTIFICATE_LIBRARY
#include "judge.cpp"
#undef CERTIFICATE_LIBRARY
#include "vault.hpp"
#include <set>
namespace {
using namespace vault;
struct Part {
  Status status=Unknown;
  vector<int> path;
};
using Mask=uint32_t;
Mask sym(int c){return Mask(1)<<c;}

struct Regions {
  const Judge& j;
  const vector<Tile>& deck;
  int limit=0,width=0;
  explicit Regions(const Judge& j,const vector<Tile>& deck,int limit,int width):
    j(j),deck(deck),limit(limit),width(width){}

  vector<Mask> order(const State& s)const{
    Mask edge[K]{},colors=0;
    s.rem.each([&](int i){
      int t=j.kind[i];
      colors|=sym(t);
      edge[t]|=sym(t);
      (j.above[i]&s.rem).each([&](int p){edge[j.kind[p]]|=sym(t);});
    });
    for(int p=0;p<K;++p)for(int a=0;a<K;++a)if(edge[a]&sym(p))edge[a]|=edge[p];
    vector<Mask> components;
    while(colors){
      // Prefer a source carrying the most debt, without changing membership.
      int debt=-1;
      Mask choose=0;
      for(auto set=colors;set;set&=set-1){
        int t=countr_zero(set);
        Mask comp=0;
        bool source=true;int cost=0;
        for(auto parents=colors;parents;parents&=parents-1){
          int r=countr_zero(parents);
          if(!(edge[r]&sym(t)))continue;
          if(!(edge[t]&sym(r))){source=false;break;}
          comp|=sym(r);cost+=s.counts[r];
        }
        if(source&&cost>debt){choose=comp;debt=cost;}
      }
      require(choose!=0);
      components.push_back(choose);colors&=~choose;
    }
    return components;
  }

  Part project(const State& s,Mask colors)const{
    vector<Tile> local;
    vector<int> index;
    for(int t=0;t<K;++t)if(colors&sym(t)){
      for(int k=0;k<s.counts[t];++k){
        // Synthetic, already removed witnesses of the starting tray.
        local.push_back({-10000-10*int(local.size()),0,10000,t});
        index.push_back(-1);
      }
    }
    int occupied=int(local.size());
    s.rem.each([&](int i){
      if(colors&sym(j.kind[i])){
        local.push_back(deck[j.id[i]]);
        index.push_back(i);
      }
    });
    auto q=make_unique<Judge>(local);
    auto state=q->start;
    for(int i=0;i<occupied;++i)state=q->step(state,q->order[i]);
    auto proof=make_unique<Vault>(*q);
    Part result;
    result.status=proof->solve(state,width,limit,1);
    if(result.status==Live){
      for(int k:q->witness(state)){
        int x=index[q->id[k]];
        require(x>=0);
        result.path.push_back(x);
      }
    }
    return result;
  }
  Part check(const State& s)const{
    auto blocks=order(s);
    if(blocks.size()<2)return {};
    Part result{Live};
    for(auto b:blocks){
      auto part=project(s,b);
      if(part.status==Dead)return {Dead};
      if(part.status==Unknown)result.status=Unknown;
      result.path.insert(result.path.end(),part.path.begin(),part.path.end());
    }
    if(result.status!=Live)return {};
    auto y=s;
    for(int i:result.path){
      require(j.lit(y,i));
      if(!j.safe(y,i))return {};
      y=j.step(y,i);
    }
    require(!y.n&&!y.tray);
    return result;
  }
};

void validate(int games){
  mt19937 rng(86992231);
  int live=0,dead=0,unknown=0,all=0,multi=0;
  for(int d=0;d<games;++d){
    vector<Tile> deck;
    int n=6+3*(d%5);
    for(int i=0;i<n;++i){
      int bound=1+rng()%4;
      int offset=(i/6)%2;
      deck.push_back({int(rng()%bound)*4+offset*(d%2?6:24),int(rng()%bound)*4,i+1,i/3});
    }
    for(int i=0;i<n;++i){
      int j=i/6*6;
      if(d%4==2)j=rng()%n;
      else j+=rng()%min(6,n-j);
      swap(deck[i].t,deck[j].t);
    }
    shuffle(deck.begin(),deck.end(),rng);
    auto j=make_unique<Judge>(deck);
    Regions r(*j,deck,4000,0);
    auto state=j->start;
    vector<int> cover(n,0);
    for(int i=0;i<n;++i)for(int k=0;k<n;++k)
      if(deck[i].z<deck[k].z&&abs(deck[i].x-deck[k].x)<8&&abs(deck[i].y-deck[k].y)<8)cover[i]|=1<<k;
    vector<signed char> ref(1<<n,-1);
    auto verify=[&](auto&& self,int mask)->bool{
      if(ref[mask]!=-1)return ref[mask]==1;
      int held[K]{},cost=0;
      bool ok=(mask==(1<<n)-1);
      for(int i=0;i<n;++i)if(mask>>i&1)++held[deck[i].t];
      for(int t:held)cost+=t%3;
      for(int i=0;i<n&&!ok;++i)if(!(mask>>i&1)&&!(cover[i]&~mask)&&
                    (cost<6||held[deck[i].t]%3==2))ok=self(self,mask|(1<<i));
      ref[mask]=ok;
      return ok;
    };
    int gone=0;
    while(state.n){
      ++all;
      auto pieces=r.order(state);
      if(pieces.size()>1){
        ++multi;
        bool answer=verify(verify,gone);
        auto result=r.check(state);
        require(result.status==Unknown||answer==(result.status==Live));
        live+=result.status==Live;dead+=result.status==Dead;unknown+=result.status==Unknown;
        if(!state.tray)require(result.status!=Unknown);
      }
      vector<int> choice;
      state.rem.each([&](int k){if(j->lit(state,k)&&j->safe(state,k))choice.push_back(k);});
      if(choice.empty())break;
      int i=choice[rng()%choice.size()];
      state=j->step(state,i);gone|=1<<j->id[i];
    }
  }
  cout<<games<<" games "<<all<<" positions "<<multi<<" splits "<<live<<" solutions "
      <<dead<<" impossible "<<unknown<<" unknown"<<endl;
}

void process(Trial& t,int low,int high,int proof,int width,fs::path dst,ofstream& file){
  Regions r(*t.j,t.deck,proof,width);
  auto& judge=*t.j;
  int lo=low,hi=high,queries=0,ignored=0;
  for(int k=low+1;k<hi;++k){
    auto& s=t.positions[k];
    auto parts=r.order(s);
    if(parts.size()<=1){++ignored;continue;}
    ++queries;
    auto p=r.check(s);
    if(p.status==Dead)hi=k;
    if(p.status==Live){lo=k;judge.remember(s,p.path);}
  }
  if(lo>low){
    ofstream out(dst/(to_string(t.id)+".witness"));
    for(int k=0;k<lo;++k)out<<judge.id[t.taps.actual[k]]<<'\n';
    for(int x:judge.witness(t.positions[lo]))out<<judge.id[x]<<'\n';
    out.close();require(bool(out));
  }
  file<<t.id<<','<<lo<<','<<hi<<','<<queries<<','<<ignored<<endl;
  cout<<t.id<<" "<<low<<".."<<high<<" -> "<<lo<<".."<<hi<<" "<<queries<<" projections"<<endl;
}
}

int main(int argc,char** argv){
  if(argc==3&&string(argv[1])=="--test"){validate(stoi(argv[2]));return 0;}
  if(argc!=7){cerr<<"deals trace bounds dest limit width\n";return 1;}
  fs::path dir=argv[4];
  int budget=stoi(argv[5]),width=stoi(argv[6]);
  require(budget>0&&width>=0&&fs::create_directories(dir));
  ofstream file(dir/"bounds.csv");
  file<<"case,lo,hi,queries,single\n";
  ifstream input(argv[3]);
  int i,l,h;
  while(input>>i>>l>>h){
    Trial t(i,argv[1],argv[2],0,0);
    require(l>=-1&&l+1<h&&h<=t.steps);
    process(t,l,h,budget,width,dir,file);
  }
  require(input.eof());
  return 0;
}
