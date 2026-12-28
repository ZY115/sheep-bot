#include "certificate.hpp"
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <thread>
using namespace certificate;
namespace fs=std::filesystem;

// Tiny exhaustive check. Independent single-click recursion, no grouping
// or transposition table shared with Judge.
static void test(int m) {
  mt19937 gen(1234091);
  long long trials=0,positive=0,negative=0,moved=0;
  for(int k=0;k<m;k++){
    int n=9+3*(k%3);
    vector<Tile> b;
    for(int j=0;j<n;++j){
      int w=3+int(k%5);
      b.push_back({4*int(gen()%w),4*int(gen()%w),j+1,j/3%(2+k%6)});
    }
    shuffle(b.begin(),b.end(),gen);
    vector<int> parent(n);
    for(int i=0;i<n;++i)for(int j=0;j<n;++j){
      if(b[i].z<b[j].z&&abs(b[i].x-b[j].x)<8&&abs(b[i].y-b[j].y)<8)parent[i]|=1<<j;
    }
    auto j=make_unique<Judge>(b);
    j->guide=6;
    require(j->solve(j->start,0)==Unknown);
    vector<signed char> ref(1<<n,-1);
    auto brute=[&](auto&& self,int mask,const State& s)->bool{
      if(ref[mask]!=-1)return ref[mask]==1;
      bool ok=mask+1==1<<n;
      array<int,K> counts{};int used=0;
      for(int h=0;h<n;++h)if(mask>>h&1)++counts[b[h].t];
      for(int c:counts)used+=c%3;
      require(used==s.tray);
      for(int i=0;i<n;++i)if(!(mask>>i&1)&&!(parent[i]&~mask)){
        int u=j->order[i];
        require(j->lit(s,u));
        if(used==6&&counts[b[i].t]%3!=2)continue;
        bool v=self(self,mask|(1<<i),j->step(s,u));ok|=v;
      }
      Status f=j->solve(s,1000000);
      require(f==(ok?Live:Dead));
      if(ok){
        ++positive;
        for(int i=0;i<n;++i)if(!(mask>>i&1)&&!(parent[i]&~mask)&&j->safe(s,j->order[i])){
          if(j->moveFirst(s,j->order[i]))require(ref[mask|(1<<i)]==1);
        }
      }else ++negative;
      ref[mask]=ok;++trials;return ok;
    };
    brute(brute,0,j->start);moved+=j->relocated;
    // Independently re-ask the whole question without solved children cached.
    Judge fresh(b);
    require(fresh.solve(fresh.start,1000000)==(ref[0]?Live:Dead));
    Judge probe(b);
    if(probe.beam(probe.start,12))require(ref[0]==1);
  }
  cout<<m<<" tiny deals, "<<trials<<" prefix states, "<<positive<<" live "<<negative
      <<" dead "<<moved<<" witness permutations checked"<<endl;
}

struct Taps {
  vector<int> actual;
  vector<bool> capture;
  void load(const fs::path& path,Judge& judge,int id){
    ifstream f(path);
    capture.assign(judge.n+1,false);
    string row;getline(f,row);int last=-1;
    while(getline(f,row)){
      int who,after,num,tile,target;
      replace(row.begin(),row.end(),',',' ');
      istringstream in(row);
      require(bool(in>>who>>after>>num>>tile>>target));
      require(who==id&&num==int(actual.size())+1&&target>=0&&target<judge.n&&tile>=0);
      require(after>=0&&(after==last||after==num-1));
      actual.push_back(judge.order[target]);capture[after]=true;last=after;
    }
    require(f.eof()&&!actual.empty());
    if(int(actual.size())<judge.n)capture[actual.size()]=true;
  }
};

struct Trial {
  const int id;
  vector<Tile> deck;
  unique_ptr<Judge> j;
  Taps taps;
  vector<State> positions;
  int lo=-1,hi=0,steps=0,unknown=0,live=0,dead=0;
  int edgeLimit,proofLimit;
  explicit Trial(int cid,const fs::path& base,const fs::path& trace,int proof,int edge):
      id(cid),edgeLimit(edge),proofLimit(proof){
    string tag=to_string(id);
    ifstream f(base/(tag+".txt"));
    Tile t;
    while(f>>t.x>>t.y>>t.z>>t.t)deck.push_back(t);
    require(f.eof());
    j=make_unique<Judge>(deck,16384);
    taps.load(trace/(tag+".taps.csv"),*j,id);
    auto s=j->start;positions.push_back(s);
    for(int next:taps.actual){
      s=j->step(s,next);positions.push_back(s);
    }
    steps=int(taps.actual.size());
    if(!s.n)require(s.tray==0);
    else{
      require(s.tray==6);
      s.rem.each([&](int i){require(!j->lit(s,i)||!j->safe(s,i));});
    }
  }
  void accept(int k) {
    vector<int> route(taps.actual.begin(),taps.actual.begin()+k);
    auto suffix=j->witness(positions[k]);
    route.insert(route.end(),suffix.begin(),suffix.end());
    j->remember(j->start,route);
    lo=max(lo,k);
  }
  void boundary(){
    hi=steps+1;
    if(steps==j->n){accept(steps);return;}
    hi=steps;
    // Monotonic along accepted actions. Search for the last live prefix.
    // An unanswered midpoint does not split the truth value, try both sides.
    priority_queue<pair<int,int>> work;
    work.emplace(hi-lo,lo);
    for(int it=0;it<26&&!work.empty()&&hi>lo+1;){
      auto [width,x]=work.top();work.pop();
      int a=max(lo,x),b=min(hi,x+width);
      if(a+1>=b)continue;
      ++it;int k=(a+b)/2;
      Status r=j->solve(positions[k],proofLimit);
      if(r==Live)accept(k);
      if(r==Dead)hi=k;
      if(r!=Live)work.emplace(k-a,a);
      if(r!=Dead)work.emplace(b-k,k);
    }
    // A witness for an alternative first tap can settle a previous timeout.
    for(int k=hi-1;k>lo&&k>=hi-2;--k){
      auto& s=positions[k];
      s.rem.each([&](int i){
        if(k>lo&&j->lit(s,i)&&j->safe(s,i)){
          auto alt=j->step(s,i);
          if(j->solve(alt,proofLimit)==Live){
            auto suffix=j->witness(alt);suffix.insert(suffix.begin(),i);
            j->remember(s,suffix);accept(k);
          }
        }
      });
    }
  }
  void evaluate(const fs::path& out){
    boundary();
    ofstream f(out/(to_string(id)+".labels.csv"));
    f<<"after,frame,x,y,judge,tray,legal,status,proof_nodes,method\n";
    for(int k=steps;k>=0;--k){
      if(!taps.capture[k]&&!(k==lo&&hi==lo+1&&hi<=steps))continue;
      auto& s=positions[k];
      s.rem.each([&](int i){
        if(!j->lit(s,i))return;
        auto before=j->nodes;
        int index=j->id[i];
        bool legal=j->safe(s,i);
        Status status=Unknown;
        char method='?';
        if(!legal){status=Dead;method='c';}
        else if(k>=hi){status=Dead;method='d';}
        else if(k<=lo&&j->moveFirst(s,i)){status=Live;method='w';}
        else if(k==lo&&hi==k+1&&hi<=steps&&taps.actual[k]==i){status=Dead;method='b';}
        else{
          State nextState=j->step(s,i);
          status=j->solve(nextState,k==lo?max(proofLimit,edgeLimit):edgeLimit);
          method=status==Live?'s':status==Dead?'e':'?';
          if(status==Live&&k>lo){
            auto route=j->witness(nextState);route.insert(route.begin(),i);
            j->remember(s,route);accept(k);
          }
        }
        if(legal){
          live+=status==Live;dead+=status==Dead;unknown+=status==Unknown;
          if(k<lo&&taps.actual[k]==i)require(status==Live);
        }
        f<<k<<','<<taps.capture[k]<<','<<deck[index].x<<','<<deck[index].y<<','<<index<<','
         <<s.tray<<','<<legal<<','<<status<<','<<j->nodes-before<<','<<method<<'\n';
      });
    }
    f.close();require(bool(f));
    if(lo>=0){
      auto path=j->witness(positions[lo]);
      ofstream w(out/(to_string(id)+".witness"));
      for(int k=0;k<lo;++k)w<<j->id[taps.actual[k]]<<'\n';
      for(int i:path)w<<j->id[i]<<'\n';
      w.close();require(bool(w));
    }
    require(hi>lo);
  }
};

#ifndef CERTIFICATE_LIBRARY
int main(int argc,char** argv){
  if(argc==3&&string(argv[1])=="--test"){test(stoi(argv[2]));return 0;}
  if(argc==5&&string(argv[1])=="--prefix"){
    ifstream f(argv[2]);
    int k=stoi(argv[3]),limit=stoi(argv[4]);
    vector<Tile> cards;Tile t;
    while(f>>t.x>>t.y>>t.z>>t.t)cards.push_back(t);
    require(f.eof()&&k>=0&&k<int(cards.size()));
    Judge j(cards);auto s=j.start;
    for(int i=0;i<k;++i)s=j.step(s,j.order[i]);
    cout<<"position,x,y,kind,state,nodes,certified"<<endl;
    for(int i=0;i<j.n;++i)if(j.lit(s,i)&&j.safe(s,i)){
      Judge fresh(cards);
      auto u=fresh.step(s,i);
      auto verdict=fresh.solve(u,limit);
      int index=j.id[i];auto target=cards[index];
      cout<<index<<','<<target.x<<','<<target.y<<','<<target.t<<','<<int(verdict)<<','
          <<fresh.nodes<<','<<(verdict==Live?int(fresh.witness(u).size())+k+1:0)<<endl;
    }
    return 0;
  }
  if(argc!=8&&argc!=9){cerr<<"judge deals ids trace new_output jobs prefix_nodes edge_nodes [beam]\n";return 2;}
  fs::path base=argv[1],trace=argv[3],out=argv[4];
  ifstream input(argv[2]);vector<int> ids;int id;
  while(input>>id)ids.push_back(id);
  require(!ids.empty()&&input.eof());
  int jobs=stoi(argv[5]),proof=stoi(argv[6]),edge=stoi(argv[7]);
  require(jobs>0&&jobs<=32&&proof>0&&edge>=0&&fs::create_directories(out));
  atomic<int> next{0};mutex lock;
  int ok=0,done=0;int64_t nodes=0,found=0,dead=0,open=0;
  ofstream log(out/"cases.csv");
  log<<"case,n,steps,lo,hi,status,boundary,nodes,solves,reordered,verified,live,dead,unknown,ms,beam,connected\n";
  auto run=[&](){
    for(int k;(k=next++)<int(ids.size());){
      auto begin=chrono::steady_clock::now();
      Trial t(ids[k],base,trace,proof,edge);
      if(argc==9)t.j->guide=stoi(argv[8]);
      t.evaluate(out);
      double ms=chrono::duration<double,milli>(chrono::steady_clock::now()-begin).count();
      auto& j=*t.j;
      lock_guard<mutex> hold(lock);
      int hit=t.hi==t.lo+1;
      ok+=hit;nodes+=j.nodes;found+=t.live;dead+=t.dead;open+=t.unknown;
      log<<t.id<<','<<j.n<<','<<t.steps<<','<<t.lo<<','<<t.hi<<','
         <<(t.steps==j.n?"won":!hit?"unknown":!t.hi?"initial":"lost")<<','
         <<(hit&&t.hi<=t.steps?t.hi:-1)<<','<<j.nodes<<','<<j.queries<<','<<j.relocated<<','
         <<j.verified<<','<<t.live<<','<<t.dead<<','<<t.unknown<<','<<ms<<','<<j.expanded<<','<<j.bridges<<endl;
      ++done;
      if(done%32==0||done==int(ids.size()))cout<<done<<" games "<<ok<<" resolved "<<nodes
        <<" states "<<found<<" live "<<dead<<" dead "<<open<<" unknown actions"<<endl;
    }
  };
  vector<thread> pool;
  for(int i=0;i<jobs;i++)pool.emplace_back(run);
  for(auto& t:pool)t.join();
  log.close();require(bool(log)&&done==int(ids.size()));
}
#endif
