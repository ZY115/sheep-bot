#include "exchange.hpp"
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
using namespace certificate;

// Independent reference: arbitrary legal single taps. No closure,
// exchange test, memo table or exploration order shared with the judge.
static void verify(int samples){
  mt19937 draw(52416321);
  int64_t states=0,live=0,offers=0,pruned=0,shadow=0;
  for(int s=0;s<samples;++s){
    int n=9+s%3*3;
    vector<Tile> cards;
    int kinds=2+draw()%max(1,n/3-1),width=2+draw()%6;
    for(int i=0;i<n;++i)cards.push_back({int(draw()%width)*4,int(draw()%width)*4,
                                       int(draw()%9),i/3%kinds});
    shuffle(cards.begin(),cards.end(),draw);
    int parent[16]{};
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)if(cards[j].z>cards[i].z&&
      abs(cards[j].x-cards[i].x)<8&&abs(cards[j].y-cards[i].y)<8)parent[i]|=1<<j;
    auto j=make_unique<ExchangeJudge>(cards);
    vector<int8_t> results(1<<n,-1);
    auto go=[&](auto&& self,int done,const State& a)->bool{
      if(results[done]>=0)return results[done];
      int used=0,tray[16]{};
      for(int i=0;i<n;++i)if(done>>i&1)++tray[cards[i].t];
      for(int i=0;i<kinds;++i)used+=tray[i]%3;
      require(used==a.tray);
      bool win=done+1==1<<n;
      for(int i=0;i<n;++i)if(!(done>>i&1)&&!(parent[i]&~done)&&
         (used<6||tray[cards[i].t]%3==2)){
        bool ok=self(self,done|(1<<i),j->step(a,j->order[i]));
        win|=ok;
      }
      j->budget=1000000;
      require(j->prove(a)==(win?Live:Dead));
      if(win)require(j->witness(a).size()==size_t(a.n));
      ++states;live+=win;results[done]=int8_t(win);return win;
    };
    bool answer=go(go,0,j->start);
    offers+=j->offers;pruned+=j->removed;shadow+=j->hidden;
    j->memo.clear();j->budget=1000000;
    require(j->prove(j->start)==(answer?Live:Dead));
  }
  cout<<samples<<" graphs "<<states<<" states "<<live<<" live "<<offers
      <<" attempts "<<pruned<<" removed "<<shadow<<" covered replacements\n";
}
int main(int argc,char**argv){
  if(argc==3&&string(argv[1])=="--verify"){verify(stoi(argv[2]));return 0;}
  if(argc!=8){cerr<<"exchange deck taps after budget cache prune output\n";return 2;}
  ifstream b(argv[1]),taps(argv[2]);
  vector<Tile> deck;Tile t;
  while(b>>t.x>>t.y>>t.z>>t.t)deck.push_back(t);
  require(b.eof()&&deck.size()&&taps.good());
  int k=stoi(argv[3]),budget=stoi(argv[4]),size=stoi(argv[5]),prune=stoi(argv[6]);
  require(k>=0&&k<int(deck.size())&&budget>0&&size>0&&(prune==0||prune==1));
  auto j=make_unique<ExchangeJudge>(deck,size,prune);
  auto state=j->start;
  vector<int> path;
  string line;getline(taps,line);
  for(int i=0;i<k;++i){
    require(bool(getline(taps,line)));
    replace(line.begin(),line.end(),',',' ');
    int c,a,step,p,u;
    istringstream row(line);require(bool(row>>c>>a>>step>>p>>u));
    require(step==i+1&&u>=0&&u<j->n);
    path.push_back(u);state=j->step(state,j->order[u]);
  }
  j->budget=budget;
  auto exact=j->prove(state);
  if(exact==Live){
    auto tail=j->witness(state);
    for(int i:tail)path.push_back(j->id[i]);
    require(path.size()==deck.size());
    ofstream output(argv[7]);
    for(int u:path)output<<u<<'\n';
    output.close();require(bool(output));
  }
  cout<<k<<","<<int(exact)<<","<<j->nodes<<","<<j->memo.size()<<","
      <<j->offers<<","<<j->removed<<","<<j->hidden<<"\n";
}
