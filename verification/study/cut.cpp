// Exact backward cuts for a fixed trajectory. Negative answers use complete
// layers only. A beam, a guess, or an unfinished layer can never certify one.
#define CERTIFICATE_LIBRARY
#include "judge.cpp"
#undef CERTIFICATE_LIBRARY
#include "vault.hpp"
namespace {
using namespace vault;
struct Bound {
  int lo,hi,layer=0;
  long long states=0,tried=0;
  vector<int> route;
};
struct Record {Set suffix,ready;int overlap,slots;};
struct Path {int pred,tile;};

Bound enumerate(const Judge& j,const vector<int>& played,int lo,int hi,int width,ostream* log=nullptr,
                ostream* gates=nullptr){
  require(-1<=lo&&lo+1<hi&&hi<=int(played.size())&&hi<=j.n+1);
  Bound a{lo,hi};
  int tap[N];
  std::fill_n(tap,j.n,int(played.size()));
  auto allowed=j.start.rem;
  for(int k=0;k<int(played.size());++k){
    tap[played[k]]=k;
    if(k<=lo)allowed.drop(played[k]);
  }
  Set below[N]{};
  for(int k=0;k<j.n;++k)j.above[k].each([&](int parent){below[parent].add(k);});
  Record initial{{},{},int(played.size()),0};
  allowed.each([&](int k){if(empty(below[k]))initial.ready.add(k);});
  vector<Record> layer{initial},next;
  vector<vector<Path>> trace;
  const unsigned size=bit_ceil(unsigned(width)*2);
  vector<int> slot(size,-1);
  auto recover=[&](int d,Path p){
    a.lo=j.n-d;
    for(int k=d-1;k>=0;--k){
      a.route.push_back(p.tile);
      if(k)p=trace[k-1][p.pred];
    }
    auto s=j.start;
    for(int k=0;k<a.lo;++k)s=j.step(s,played[k]);
    for(int k:a.route)s=j.step(s,k);
    require(!s.n&&!s.tray&&a.lo<a.hi);
  };
  for(int d=1;d<=j.n-lo-1;++d){
    next.clear();
    vector<Path> edges;
    std::fill(slot.begin(),slot.end(),-1);
    int last=lo;
    for(int k=0;k<int(layer.size());++k){
      const Record& s=layer[k];
      for(Set x=s.ready;!empty(x);){
        int i=first(x);x.drop(i);
        ++a.tried;
        int held=(3-(s.suffix&j.color[j.kind[i]]).count()%3)%3;
        int use=s.slots+(held?-1:2);
        if(use>6)continue;
        Record q=s;
        q.suffix.add(i);
        unsigned h=Hash{}(q.suffix)&(size-1);
        while(slot[h]>=0&&next[slot[h]].suffix!=q.suffix)h=(h+1)&(size-1);
        if(slot[h]>=0)continue;
        if(next.size()==size_t(width))return a;
        q.overlap=min(q.overlap,tap[i]);
        if(q.overlap>=j.n-d){
          // This suffix is precisely the complement of the first n-d taps.
          // It maximizes the prefix only if all previous layers were complete.
          require(a.hi==j.n-d+1);
          recover(d,{k,i});return a;
        }
        last=max(last,q.overlap);
        q.slots=use;
        q.ready.drop(i);
        j.above[i].each([&](int p){
          if(allowed.has(p)&&subset(below[p],q.suffix))q.ready.add(p);
        });
        slot[h]=int(next.size());
        next.push_back(q);edges.push_back({k,i});
      }
    }
    a.states+=next.size();a.layer=d;
    if(gates&&d>=24&&d%3==0){
      // Local replay only. Save completed legal suffixes, prioritizing
      // cuts with no tray debt. A sample is useful only for positive proofs.
      mt19937 chooser(38421913u+d);
      vector<int> pick;
      int count=0;
      for(int i=0;i<int(next.size());++i){
        auto& p=next[i];
        if(p.slots==0&&pick.size()<8192)pick.push_back(i);
        else if(p.slots>0){
          ++count;
          if(count<=96)pick.push_back(i);
          else{
            int rank=int(chooser()%count);
            if(rank<96&&next[pick[rank]].slots>0)pick[rank]=i;
          }
        }
      }
      for(int i:pick){
        auto& p=next[i];
        *gates<<d<<' '<<p.slots<<' '<<p.overlap;
        auto e=edges[i];
        for(int r=d-1;r>=0;--r){
          *gates<<' '<<j.id[e.tile];
          if(r)e=trace[r-1][e.pred];
        }
        *gates<<'\n';
      }
    }
    if(log){
      Set all=allowed,any{};
      int occupied[7]{};
      for(auto& item:next){
        ++occupied[item.slots];
        all=all&item.suffix;any=any|item.suffix;
      }
      *log<<d<<','<<next.size()<<','<<all.count()<<','<<any.count()<<','<<last;
      for(int n:occupied)*log<<','<<n;
      *log<<endl;
    }
    // No suffix of this length can co-exist with any longer prefix.
    // If the layer is empty, even the shortest remaining prefix is dead.
    a.hi=min(a.hi,last+1);
    require(a.hi>a.lo);
    if(a.hi==a.lo+1)return a;
    layer.swap(next);trace.emplace_back(std::move(edges));
  }
  require(false);return a;
}

void validate(int trials){
  mt19937 rng(750712309);
  int64_t no=0,yes=0,cuts=0,total=0;
  for(int h=0;h<trials;++h){
    int n=6+3*(h%4);
    vector<Tile> t;
    for(int k=0;k<n;++k){
      int m=1+int(rng()%6);
      t.push_back({int(4*(rng()%m)),int(4*(rng()%m)),k+1,k/3%(1+h%6)});
    }
    for(int i=1;i<n;++i)swap(t[i].t,t[rng()%(i+1)].t);
    shuffle(t.begin(),t.end(),rng);
    vector<int> over(n);
    for(int i=0;i<n;++i)for(int k=0;k<n;++k)
      if(t[i].z<t[k].z&&abs(t[i].x-t[k].x)<8&&abs(t[i].y-t[k].y)<8)over[i]|=1<<k;
    vector<signed char> f(1<<n,-1);
    auto visit=[&](auto&& self,int mask)->bool{
      if(f[mask]>=0)return f[mask]==1;
      ++total;
      int count[K]{},now=0;
      for(int i=0;i<n;++i)if(mask>>i&1)++count[t[i].t];
      for(int x:count)now+=x%3;
      bool live=mask==(1<<n)-1;
      for(int i=0;i<n;++i)
        if(!(mask>>i&1)&&!(over[i]&~mask)&&(now<6||count[t[i].t]%3==2))
          live|=self(self,mask|(1<<i));
      f[mask]=live;return live;
    };
    visit(visit,0);
    auto j=make_unique<Judge>(t);
    auto s=j->start;
    vector<int> taps;int mask=0,truth=-1;
    for(;;){
      require(f[mask]!=-1);
      if(f[mask])truth=int(taps.size());
      vector<int> options;
      s.rem.each([&](int i){if(j->lit(s,i)&&j->safe(s,i))options.push_back(i);});
      if(options.empty())break;
      int k=options[rng()%options.size()];
      s=j->step(s,k);taps.push_back(k);mask|=1<<j->id[k];
    }
    if(!s.n)continue;
    int lower=truth>0?int(rng()%(truth+1))-1:-1;
    auto exact=enumerate(*j,taps,lower,int(taps.size()),8192);
    require(exact.lo==truth&&exact.hi==truth+1);
    auto limited=enumerate(*j,taps,lower,int(taps.size()),1+rng()%20);
    require(limited.lo<=truth&&truth<limited.hi);
    cuts+=limited.hi<=int(taps.size())-1;
    no+=truth<0;yes+=truth>=0;
  }
  cout<<trials<<" trials "<<total<<" forward states "<<no<<" dead deals "<<yes
      <<" lost along play "<<cuts<<" cuts with narrow limits"<<endl;
}
struct Row{int id,lo,hi;};
}

int main(int argc,char** argv){
  if(argc==3&&string(argv[1])=="--test"){validate(stoi(argv[2]));return 0;}
  if(argc!=7&&argc!=8){cerr<<"deals trace bounds dest workers width [profile]\n";return 1;}
  bool profile=argc==8&&string(argv[7])=="profile";
  fs::path dir=argv[4];
  int jobs=stoi(argv[5]),width=stoi(argv[6]);
  if(jobs<1||jobs>16||width<1||width>10000000)return 2;
  vector<Row> todo;Row p;
  ifstream in(argv[3]);
  while(in>>p.id>>p.lo>>p.hi)todo.push_back(p);
  require(in.eof()&&!todo.empty()&&fs::create_directories(dir));
  ofstream table(dir/"bounds.csv");
  table<<"case,lo,hi,complete_layers,states,attempts\n";
  atomic<int> next{0};mutex mu;int turns=0,finished=0,unwinnable=0,cut=0;
  auto work=[&](){
    for(int h;(h=next++)<int(todo.size());){
      auto [id,lower,upper]=todo[h];
      Trial t(id,argv[1],argv[2],0,0);
      ofstream log,gates;
      if(profile){
        log.open(dir/(to_string(id)+".csv"));
        gates.open(dir/(to_string(id)+".tails"));
        log<<"length,size,essential,possible,cap,c0,c1,c2,c3,c4,c5,c6\n";
      }
      auto a=enumerate(*t.j,t.taps.actual,lower,upper,width,profile?&log:nullptr,profile?&gates:nullptr);
      if(a.lo>lower){
        ofstream f(dir/(to_string(id)+".witness"));
        for(int i=0;i<a.lo;++i)f<<t.j->id[t.taps.actual[i]]<<'\n';
        for(int k:a.route)f<<t.j->id[k]<<'\n';
        f.close();require(bool(f));
      }
      lock_guard<mutex> hold(mu);
      table<<id<<','<<a.lo<<','<<a.hi<<','<<a.layer<<','<<a.states<<','<<a.tried<<endl;
      ++turns;cut+=upper-a.hi;unwinnable+=a.hi==0;finished+=a.lo+1==a.hi;
      if(turns%8==0||turns==int(todo.size()))
        cout<<turns<<" deals "<<finished<<" resolved "<<unwinnable<<" dead from start "
            <<cut<<" prefixes cut"<<endl;
    }
  };
  vector<thread> pool;
  for(int k=0;k<jobs;++k)pool.emplace_back(work);
  for(auto& t:pool)t.join();
  return 0;
}
