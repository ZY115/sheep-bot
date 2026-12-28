// Meet an independently certified suffix at a prescribed tray, by solving
// the complementary prefix. The padding exists only in the local verifier.
#define CERTIFICATE_LIBRARY
#include "judge.cpp"
#undef CERTIFICATE_LIBRARY
#include "vault.hpp"
namespace {
using namespace vault;
struct Gate {
  int slots=0,cap=0;
  vector<int> tail;
};
struct FirstHalf {
  const Judge& original;
  unique_ptr<Judge> small;
  vector<int> to,from;
  int real=0,slots=0;
  FirstHalf(const Judge& full,const vector<Tile>& deck,const Gate& end):original(full){
    State cut;
    int final[K]{};
    for(int i:end.tail){
      require(i>=0&&i<full.n&&!cut.rem.has(i));
      cut.rem.add(i);++cut.n;
      ++final[full.kind[i]];
    }
    for(int t=0;t<K;++t){
      cut.counts[t]=(3-final[t]%3)%3;
      cut.tray+=cut.counts[t];
    }
    slots=cut.tray;
    require(slots==end.slots);
    auto check=cut;
    for(int i:end.tail)check=full.step(check,i);
    require(!check.tray&&!check.n);
    Set gone{};
    vector<Tile> shortDeck;
    from.assign(full.n,-1);
    for(int i=0;i<full.n;++i)if(!cut.rem.has(i)){
      require(empty(full.above[i]&cut.rem));
      from[i]=int(shortDeck.size());
      shortDeck.push_back(deck[full.id[i]]);
      to.push_back(i);
    }
    real=int(to.size());
    // Append only the outstanding complements, all below the entire
    // prefix. No dummy may be tapped while a real card is in play.
    for(int t=0;t<K;++t)for(int q=0;q<final[t]%3;++q)
      shortDeck.push_back({-6378-10*int(shortDeck.size()),0,-10000,t});
    small=make_unique<Judge>(shortDeck);
    auto& s=*small;
    for(int k=0;k<real;++k){
      require(s.id[k]==k);gone.add(k);
      s.load[k]+=s.n-real;
    }
    for(int k=real;k<s.n;++k){
      s.above[k]=gone;s.deps[k]=gone|Vault::bitOf(k);
    }
  }
  Status attempt(const vector<int>& taps,const Gate& end,int prefix,int width,int budget,
                 int mode,vector<int>& solution){
    auto& j=*small;
    auto s=j.start;
    for(int k=0;k<prefix;++k){
      int g=from[taps[k]];
      require(g>=0&&prefix<=end.cap);
      s=j.step(s,g);
    }
    if(s.n&& !j.memo.contains(s.rem)){
      auto search=make_unique<Vault>(j);
      auto result=search->solve(s,width,budget,mode);
      if(result!=Live)return result;
    }
    solution.clear();
    for(int k:j.witness(s))if(k<real)solution.push_back(to[k]);
    require(int(solution.size())==real-prefix);
    solution.insert(solution.end(),end.tail.begin(),end.tail.end());
    auto v=original.start;
    for(int k=0;k<prefix;++k)v=original.step(v,taps[k]);
    for(int i:solution)v=original.step(v,i);
    require(!v.n&&!v.tray);
    return Live;
  }
};
vector<Gate> load(const Trial& t,fs::path path){
  vector<Gate> work;ifstream input(path);
  int n;Gate e;
  while(input>>n>>e.slots>>e.cap){
    require(n>0&&n<t.j->n);
    e.tail.resize(n);
    for(auto& slot:e.tail){int i=-1;require(bool(input>>i)&&i>=0&&i<t.j->n);slot=t.j->order[i];}
    int b=0;
    while(b<t.steps&&find(e.tail.begin(),e.tail.end(),t.taps.actual[b])==e.tail.end())++b;
    require(b==e.cap);work.push_back(e);
  }
  require(input.eof());
  return work;
}
struct Join {
  Trial& t;
  int lo,hi,tests=0,conclusive=0,instances=0,deepest=0,slack=0;
  vector<int> found;
  void work(vector<Gate>& gates,int width,int budget,int limit,int mode,int seed){
    mt19937 rnd(seed);
    shuffle(gates.begin(),gates.end(),rnd);
    auto utility=[&](auto& g){
      // Prefer empty, late cuts. Other orderings also probe the narrow
      // part of the reverse graph or avoid interfering with observed taps.
      int n=int(g.tail.size());
      switch(mode){
        case 0:return n-100*g.slots;
        case 1:return n+3*min(g.cap,hi-1)-10*g.slots;
        case 2:return -abs(n-t.j->n/3)*10-g.slots;
        case 3:return n+min(g.cap,hi-1)-2*g.slots;
        default:return 0;
      }
    };
    stable_sort(gates.begin(),gates.end(),[&](auto& a,auto& b){return utility(a)>utility(b);});
    for(auto& gate:gates){
      if(lo+1==hi||instances>=limit)break;
      int cap=min({gate.cap,hi-1,t.j->n-int(gate.tail.size())});
      if(cap<=lo)continue;
      ++instances;
      FirstHalf first(*t.j,t.deck,gate);
      vector<int> options;
      if(lo<0)options.push_back(0);
      if(cap>lo+1)options.push_back(cap);
      if(cap>lo+3)options.push_back((cap+lo+1)/2);
      options.push_back(lo+1);
      for(int k:options)if(k>lo&&k<=cap){
        ++tests;
        vector<int> route;
        auto status=first.attempt(t.taps.actual,gate,k,width,budget,1+(instances%7),route);
        if(status==Dead){++conclusive;if(!k)break;}
        if(status==Live){
          t.j->remember(t.positions[k],route);
          lo=k;deepest=int(gate.tail.size());slack=gate.slots;
          found=std::move(route);
          if(!k)break;
        }
      }
    }
  }
};

void testJoin(int deals){
  int cases=0,possible=0,forced=0;
  mt19937 rng(70278419);
  for(int d=0;d<deals;++d){
    vector<Tile> v;
    int n=6+3*(d%4);
    for(int k=0;k<n;++k){
      int m=2+rng()%4;
      v.push_back({4*int(rng()%m),4*int(rng()%m),k+1,k/3});
    }
    for(int i=1;i<n;++i)swap(v[i].t,v[rng()%(i+1)].t);
    shuffle(v.begin(),v.end(),rng);
    auto q=make_unique<Judge>(v);
    auto& j=*q;
    Gate gate;
    Set suffix;
    int target=1+rng()%(n-1);
    int counts[K]{};
    for(int k=0;k<target;++k){
      vector<int> choices;
      for(int i=0;i<n;++i){
        if(suffix.has(i)||(gate.slots>4&&!counts[j.kind[i]]))continue;
        bool available=true;
        for(int l=0;l<n;++l)if(!suffix.has(l)&&j.above[l].has(i))available=false;
        if(available)choices.push_back(i);
      }
      if(choices.empty())break;
      int i=choices[rng()%choices.size()];
      auto& cost=counts[j.kind[i]];
      gate.slots+=cost?-1:2;
      cost=(cost+2)%3;
      gate.tail.push_back(i);suffix.add(i);
    }
    reverse(gate.tail.begin(),gate.tail.end());
    auto s=j.start;
    vector<int> fixed;
    while((rng()%4)!=0){
      vector<int> options;
      s.rem.each([&](int i){if(!suffix.has(i)&&j.lit(s,i)&&j.safe(s,i))options.push_back(i);});
      if(!options.size())break;
      int k=options[rng()%options.size()];
      fixed.push_back(k);s=j.step(s,k);
    }
    vector<signed char> memo(1<<n,-1);
    auto valid=[&](auto&& self,const State& p)->bool{
      if(p.rem==suffix)return true;
      int mask=int(p.rem.w[0]);
      if(memo[mask]>=0)return memo[mask];
      bool ok=false;
      minusSet(p.rem,suffix).each([&](int i){
        if(!ok&&j.lit(p,i)&&j.safe(p,i))ok=self(self,j.step(p,i));
      });
      memo[mask]=ok;return ok;
    };
    gate.cap=int(fixed.size());
    bool truth=valid(valid,s);
    vector<int> solution;
    FirstHalf a(j,v,gate);
    auto z=a.attempt(fixed,gate,int(fixed.size()),d%2?3:0,65536,1,solution);
    require(z==(truth?Live:Dead));
    ++cases;possible+=truth;forced+=gate.slots>0;
  }
  cout<<cases<<" joins "<<possible<<" feasible "<<forced<<" non-empty cuts"<<endl;
}
}
int main(int argc,char**argv){
  if(argc==3&&string(argv[1])=="--test"){testJoin(stoi(argv[2]));return 0;}
  if(argc!=12){cerr<<"deals trace bounds tails dest workers width budget attempts mode seed\n";return 1;}
  fs::path src=argv[4],dir=argv[5];
  int jobs=stoi(argv[6]),width=stoi(argv[7]),budget=stoi(argv[8]),limit=stoi(argv[9]),
      mode=stoi(argv[10]),seed=stoi(argv[11]);
  require(jobs>0&&jobs<=16&&width>=0&&budget>=0&&limit>0&&mode>=0&&mode<=4);
  ifstream input(argv[3]);int id,l,h;
  vector<array<int,3>> data;
  while(input>>id>>l>>h)data.push_back({id,l,h});
  require(input.eof()&&!data.empty()&&fs::create_directories(dir));
  ofstream report(dir/"bounds.csv");
  report<<"case,lo,hi,instances,tests,dead_halves,goal,slots\n";
  atomic<int> next{0};mutex guard;
  auto work=[&](){
    for(int u;(u=next++)<int(data.size());){
      auto [i,lo,hi]=data[u];
      Trial t(i,argv[1],argv[2],0,0);
      auto gates=load(t,src/(to_string(i)+".tails"));
      Join a{t,lo,hi};
      a.work(gates,width,budget,limit,mode,seed+i);
      if(a.lo>lo){
        t.accept(a.lo);
        ofstream f(dir/(to_string(i)+".witness"));
        for(int k=0;k<a.lo;++k)f<<t.j->id[t.taps.actual[k]]<<'\n';
        for(int k:a.found)f<<t.j->id[k]<<'\n';
        f.close();require(bool(f));
      }
      lock_guard<mutex> lock(guard);
      report<<i<<','<<a.lo<<','<<hi<<','<<a.instances<<','<<a.tests<<','<<a.conclusive<<','
            <<a.deepest<<','<<a.slack<<endl;
      cout<<i<<" "<<lo<<".."<<hi<<" -> "<<a.lo<<".."<<hi<<" of "<<gates.size()<<" suffixes "
          <<a.instances<<" examined "<<a.tests<<" attempts "<<a.conclusive<<" ruled out"<<endl;
    }
  };
  vector<thread> pool;
  for(int i=0;i<jobs;++i)pool.emplace_back(work);
  for(auto& t:pool)t.join();
  return 0;
}
