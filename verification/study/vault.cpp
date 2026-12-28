// Offline proofs on synthetic traces. This file does not enter any player.
#define CERTIFICATE_LIBRARY
#include "judge.cpp"
#undef CERTIFICATE_LIBRARY
#include "vault.hpp"

namespace {
using namespace vault;
void validate(int deals){
  mt19937 random(314215);
  int64_t states=0,wins=0,losses=0,fast=0,covered=0,term=0,reused=0;
  for(int d=0;d<deals;++d){
    int n=d%8==0?18:6+3*(d%4);
    vector<Tile> tiles;
    for(int j=0;j<n;++j){
      int m=n==18?2+random()%2:2+random()%5;
      int x=4*(random()%m),y=4*(random()%m);
      if(d%3==1&&j%2)x+=40*j;
      tiles.push_back({x,y,j+1,j/3%int(n==18?6:1+d%5)});
    }
    shuffle(tiles.begin(),tiles.end(),random);
    for(int k=1;k<n;++k)swap(tiles[k].t,tiles[random()%(k+1)].t);
    vector<int> above(n);
    for(int i=0;i<n;++i)for(int p=0;p<n;++p)
      if(tiles[p].z>tiles[i].z&&abs(tiles[p].x-tiles[i].x)<8&&abs(tiles[p].y-tiles[i].y)<8)above[i]|=1<<p;
    vector<signed char> reference(1<<n,-1);
    auto judge=make_unique<Judge>(tiles);
    auto v=make_unique<Vault>(*judge);
    require(v->exact(judge->start,0)==Unknown);
    unordered_map<Set,bool,Hash> equivalence;
    auto walk=[&](auto&& self,int mask,const State& s)->bool{
      if(reference[mask]>=0)return reference[mask]==1;
      bool can=mask+1==(1<<n);
      int counts[K]{};int slot=0;
      for(int i=0;i<n;++i)if(mask>>i&1)++counts[tiles[i].t];
      for(int a:counts)slot+=a%3;
      require(slot==s.tray&&slot<=6);
      Set open=v->light(s);
      for(int i=0;i<n;++i)if(!(mask>>i&1)&&!(above[i]&~mask)){
        int a=judge->order[i];
        require(open.has(a));
        if(slot==6&&counts[tiles[i].t]%3!=2)continue;
        auto q=judge->step(s,a);
        require(v->advance(q,open,Vault::bitOf(a))==v->light(q));
        can|=self(self,mask|(1<<i),q);
      }
      auto [it,added]=equivalence.emplace(v->key(s),can);
      require(it->second==can);reused+=!added;
      auto truth=v->exact(s,100000);
      require(truth==(can?Live:Dead));
      if(can){judge->witness(s);++wins;}else ++losses;
      reference[mask]=can;++states;
      return can;
    };
    bool solution=walk(walk,0,judge->start);
    auto plain=make_unique<Judge>(tiles);
    auto launch=make_unique<Vault>(*plain);
    bool found=launch->beam(plain->start,16,1+d%2);
    if(found){require(solution);plain->witness(plain->start);}
    fast+=found;
    require(launch->exact(plain->start,100000)==(solution?Live:Dead));
    covered+=v->skipped;term+=v->terminal;
  }
  cout<<deals<<" deals "<<states<<" states "<<wins<<" solvable "<<losses<<" impossible "
      <<reused<<" repeated keys "<<covered<<" reduced moves "<<term<<" forced steps "
      <<fast<<" beam witnesses"<<endl;
}

struct Row {
  int id,lo,hi;
};
struct Result {
  int lo,hi;
  long long expanded,exact,duplicates,attempts,skipped;
  int witnesses=0,proved=0,unknown=0;
};
Result process(Row input,fs::path base,fs::path trace,fs::path dest,int width,int allowance,int mode,int tries){
  const int id=input.id;
  Trial t(id,base,trace,0,0);
  auto& j=*t.j;
  auto v=make_unique<Vault>(j);
  Result out{input.lo,input.hi};
  require(-1<=out.lo&&out.lo<out.hi&&out.hi<=t.steps);
  // Resolve the optimistic boundary first, then find the deepest witnessed
  // prefix. Timeouts at one prefix cannot prune either side.
  priority_queue<pair<int,int>> segments;
  vector<char> tried(t.steps+1);
  auto ask=[&](int k){
    if(tries<=0||k<=out.lo||k>=out.hi||tried[k])return;
    tried[k]=1;--tries;
    auto answer=v->solve(t.positions[k],width,allowance,mode);
    if(answer==Live){
      out.lo=k;++out.witnesses;
      t.accept(k);
    }else if(answer==Dead){out.hi=k;++out.proved;}
    else ++out.unknown;
  };
  ask(out.hi-1);
  if(out.lo<0)ask(0);
  segments.emplace(out.hi-out.lo,out.lo);
  while(tries>0&&out.hi>out.lo+1&&!segments.empty()){
    auto [length,left]=segments.top();segments.pop();
    int a=max(left,out.lo),b=min(left+length,out.hi);
    if(b<=a+1)continue;
    int m=(a+b)/2;
    ask(m);
    if(out.lo<m)segments.emplace(m-a,a);
    if(out.hi>m)segments.emplace(b-m,m);
  }
  require(out.hi>out.lo);
  out.expanded=v->expanded;out.exact=v->nodes;out.duplicates=v->duplicates;
  out.attempts=v->attempts;out.skipped=v->skipped;
  if(out.lo>input.lo){
    auto p=j.witness(t.positions[out.lo]);
    ofstream f(dest/(to_string(id)+".witness"));
    for(int k=0;k<out.lo;++k)f<<j.id[t.taps.actual[k]]<<'\n';
    for(int k:p)f<<j.id[k]<<'\n';
    f.close();require(bool(f));
  }
  return out;
}
}

int main(int argc,char** argv){
  if(argc==3&&string(argv[1])=="--test"){validate(stoi(argv[2]));return 0;}
  if(argc!=10){cerr<<"deals trace bounds dest workers width proof_limit mode probes\n";return 1;}
  fs::path dir=argv[4];
  int jobs=stoi(argv[5]),width=stoi(argv[6]),proof=stoi(argv[7]),mode=stoi(argv[8]),probes=stoi(argv[9]);
  if(jobs<1||jobs>32||width<0||proof<0||probes<=0||mode<0||mode>7)return 2;
  ifstream f(argv[3]);
  vector<Row> data;
  Row p;
  while(f>>p.id>>p.lo>>p.hi)data.push_back(p);
  require(f.eof()&&!data.empty()&&fs::create_directories(dir));
  ofstream table(dir/"bounds.csv");
  table<<"case,lo,hi,observed,impossible,timeout,expanded,dfs,duplicate,offered,skipped\n";
  long long explored=0,expanded=0,shift=0;
  int total=0,ok=0,start=0;
  atomic<int> next{0};mutex mu;
  auto work=[&](){
    for(int ix;(ix=next++)<int(data.size());){
      auto trial=data[ix];
      auto a=process(trial,argv[1],argv[2],dir,width,proof,mode,probes);
      lock_guard<mutex> lock(mu);
      table<<trial.id<<','<<a.lo<<','<<a.hi<<','<<a.witnesses<<','<<a.proved<<','<<a.unknown<<','
           <<a.expanded<<','<<a.exact<<','<<a.duplicates<<','<<a.attempts<<','<<a.skipped<<endl;
      explored+=a.exact;expanded+=a.expanded;
      ++total;ok+=a.hi==a.lo+1;start+=trial.lo<0&&a.lo>=0;
      shift+=a.lo-trial.lo+trial.hi-a.hi;
      if(total%16==0||total==int(data.size()))cout<<total<<" deals "<<ok<<" resolved "<<start
        <<" starts "<<shift<<" narrower "<<explored<<" exact states "<<expanded<<" beam states"<<endl;
    }
  };
  vector<thread> pool;
  for(int k=0;k<jobs;++k)pool.emplace_back(work);
  for(auto& t:pool)t.join();
  table.close();require(bool(table)&&total==int(data.size()));
}
