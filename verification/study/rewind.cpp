// Certify remaining late failures from the opposite direction.
#define CERTIFICATE_LIBRARY
#include "judge.cpp"
#undef CERTIFICATE_LIBRARY
#include "rewind.hpp"

namespace {
using namespace rewind_search;
void validate(int games){
  mt19937 gen(1327917);
  long long count=0,ok=0,solutions=0,misses=0,bridges=0,visits=0;
  for(int g=0;g<games;++g){
    int n=6+(g%4)*3;
    vector<Tile> tiles;
    for(int j=0;j<n;++j){
      int mod=2+int(gen()%5);
      tiles.push_back({4*int(gen()%mod),4*int(gen()%mod),j+1,(j/3)%(1+g%5)});
    }
    shuffle(tiles.begin(),tiles.end(),gen);
    for(int j=1;j<n;++j)swap(tiles[j].t,tiles[gen()%(j+1)].t);
    vector<int> parents(n);
    for(int j=0;j<n;++j)for(int k=0;k<n;++k)
      if(tiles[j].z<tiles[k].z&&abs(tiles[j].x-tiles[k].x)<8&&abs(tiles[j].y-tiles[k].y)<8)
        parents[j]|=1<<k;
    auto judge=make_unique<Judge>(tiles);
    vector<int> seq;
    vector<State> states{judge->start};
    vector<signed char> ref(1<<n,-1);
    auto solve=[&](auto&& self,int mask,const State& s)->bool{
      if(ref[mask]>=0)return ref[mask]==1;
      bool live=mask==(1<<n)-1;
      int h[K]{},cost=0;
      for(int k=0;k<n;++k)if(mask>>k&1)++h[tiles[k].t];
      for(int c:h)cost+=c%3;
      require(s.tray==cost&&cost<=6);
      ++count;
      for(int i=0;i<n;++i)if(!(mask>>i&1)&&!(parents[i]&~mask)){
        int t=tiles[i].t;
        if(cost==6&&h[t]%3!=2)continue;
        int k=judge->order[i];
        auto next=judge->step(s,k),p=next;
        require(Back::canUndo(next,t));
        Back::undo(p,k,t);
        require(p.rem==s.rem&&p.n==s.n&&p.counts==s.counts&&p.tray==s.tray);
        live|=self(self,mask|(1<<i),next);
      }
      ok+=live;
      ref[mask]=live;
      return live;
    };
    bool possible=solve(solve,0,judge->start);
    int mask=0,last=-1;
    vector<int> masks{0};
    while(true){
      auto p=states.back();
      if(ref[mask])last=int(seq.size());
      vector<int> moves;
      p.rem.each([&](int i){if(judge->lit(p,i)&&judge->safe(p,i))moves.push_back(i);});
      if(moves.empty())break;
      int k=moves[gen()%moves.size()];
      seq.push_back(k);states.push_back(judge->step(p,k));
      mask|=1<<judge->id[k];masks.push_back(mask);
    }
    require(possible==(last>=0));
    auto back=make_unique<Back>(*judge,seq,states,g%3);
    // In small deals this can also test that pruning does not invent a win.
    int high=std::min(int(seq.size()),int(1+gen()%n));
    auto found=back->search(-1,high,1+gen()%16,g%2?0:20);
    require(found.best<=last&&found.best<high);
    if(found.best>=0){
      auto k=found.best;
      require(ref[masks[k]]==1);
      auto s=states[k];
      for(int x:found.route)s=judge->step(s,x);
      require(!s.n&&!s.tray);
      ++solutions;
    }
    visits+=found.expanded;bridges+=found.bridges;
    misses+=found.best<min(last,high-1);
    if(n<=12&&g%13==0){
      auto wide=back->search(-1,high,4096,0);
      require(wide.best==min(last,high-1));
    }
  }
  cout<<games<<" deals "<<count<<" states "<<ok<<" live "<<solutions<<" witnesses "
      <<misses<<" missed boundaries "<<bridges<<" attempts "<<visits<<" expansions"<<endl;
}
struct Row{int id,lo,hi;};
}

int main(int argc,char** argv){
  using namespace rewind_search;
  if(argc==3&&string(argv[1])=="--test"){validate(stoi(argv[2]));return 0;}
  if(argc!=9){cerr<<"deals trace bounds dest workers width budget strategy\n";return 1;}
  fs::path dir=argv[4];
  int jobs=stoi(argv[5]),width=stoi(argv[6]),effort=stoi(argv[7]),mode=stoi(argv[8]);
  if(jobs<1||jobs>32||width<1||width>100000||effort<0||mode<0||mode>2)return 2;
  vector<Row> data;Row p;
  ifstream input(argv[3]);
  while(input>>p.id>>p.lo>>p.hi)data.push_back(p);
  require(input.eof()&&!data.empty()&&fs::create_directories(dir));
  ofstream table(dir/"bounds.csv");
  table<<"case,lo,hi,depth,visits,candidates,bridges,bridge_nodes,duplicates\n";
  atomic<int> next{0};mutex mu;int turns=0,first=0,advanced=0,solved=0,progress=0;
  auto worker=[&](){
    for(int h;(h=next++)<int(data.size());){
      auto [id,lower,upper]=data[h];
      Trial t(id,argv[1],argv[2],0,0);
      auto b=make_unique<Back>(*t.j,t.taps.actual,t.positions,mode);
      auto r=b->search(lower,upper,width,effort);
      if(r.best>lower){
        t.accept(r.best);
        ofstream route(dir/(to_string(id)+".witness"));
        for(int k=0;k<r.best;++k)route<<t.j->id[t.taps.actual[k]]<<'\n';
        for(int v:r.route)route<<t.j->id[v]<<'\n';
        route.close();require(bool(route));
      }
      lock_guard<mutex> hold(mu);
      table<<id<<','<<r.best<<','<<upper<<','<<r.maxdepth<<','<<r.expanded<<','<<r.touched
           <<','<<r.bridges<<','<<r.met<<','<<r.dups<<endl;
      ++turns;
      solved+=r.best+1==upper;
      first+=r.best>lower&&lower<0;
      advanced+=r.best>lower;
      progress+=r.best-lower;
      if(turns%8==0||turns==int(data.size()))
        cout<<turns<<" deals "<<advanced<<" advances "<<solved<<" resolved "
            <<first<<" first witnesses "<<progress<<" narrower"<<endl;
    }
  };
  vector<thread> workers;
  for(int i=0;i<jobs;++i)workers.emplace_back(worker);
  for(auto& t:workers)t.join();
  return 0;
}
