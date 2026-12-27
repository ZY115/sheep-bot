// Independent, offline perfect-information evaluator. It does not link
// the actor, image controller, game generator or their model files.
#include "exchange.hpp"
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
using namespace certificate;

namespace {
struct Question {
  int step,pick;
  int status=Unknown;
  int64_t nodes=0;
  vector<int> line;
};

static void try_question(ExchangeJudge& j,const vector<State>& states,const vector<int>& history,
                         Question& q,int allowance,int guide,bool plain){
  int t=q.step;
  require(t>=0&&t<int(states.size())&&q.pick>=0&&q.pick<j.n);
  int choice=j.order[q.pick];
  const auto& before=states[t];
  auto s=j.step(before,choice);
  if(q.status!=Unknown)return;
  auto used=j.nodes;
  if(j.moveFirst(before,choice)){
    auto path=j.witness(before);
    auto it=find(path.begin(),path.end(),choice);
    require(it!=path.end());path.erase(it);
    j.remember(s,path);
    q.status=Live;
  }else{
    j.releaseDead();
    j.budget=allowance;
    q.status=plain?j.search(s,0):j.prove(s);
    if(q.status==Unknown&&guide>0&&j.beam(s,guide))q.status=Live;
  }
  q.nodes+=j.nodes-used;
  if(q.status!=Live)return;
  auto tail=j.witness(s);
  vector<int> route(history.begin(),history.begin()+t);
  route.push_back(choice);
  route.insert(route.end(),tail.begin(),tail.end());
  j.remember(j.start,route);
  for(int i:tail)q.line.push_back(j.id[i]);
}

void verify_board(const vector<Tile>& cards,int budget,int beam,bool plain){
  int n,r;
  require(bool(cin>>n>>r)&&n>=0&&n<=int(cards.size())&&r>=0&&r<=1000);
  auto ptr=make_unique<ExchangeJudge>(cards,750000,!plain);
  auto& judge=*ptr;
  vector<State> states{judge.start};
  vector<int> history;
  for(int i=0;i<n;++i){
    int key;require(bool(cin>>key)&&key>=0&&key<judge.n);
    history.push_back(judge.order[key]);
    states.push_back(judge.step(states.back(),history.back()));
  }
  if(n==judge.n&&!plain)judge.remember(judge.start,history);
  vector<Question> jobs(r);
  vector<int> order(r);
  iota(order.begin(),order.end(),0);
  for(auto& q:jobs)require(bool(cin>>q.step>>q.pick));
  stable_sort(order.begin(),order.end(),[&](int a,int b){return jobs[a].step>jobs[b].step;});
  for(int k:order)try_question(judge,states,history,jobs[k],budget,beam,plain);
  // A route found at an earlier step may also certify a later alternative.
  for(int k:order)try_question(judge,states,history,jobs[k],0,0,plain);
  for(auto& q:jobs){
    cout<<q.status<<' '<<q.nodes;
    for(int i:q.line)cout<<' '<<i;
    cout<<'\n';
  }
}
}

int main(int argc,char**argv){
  if(argc!=5)return 1;
  vector<Tile> cards;Tile t;
  ifstream board(argv[1]);
  while(board>>t.x>>t.y>>t.z>>t.t)cards.push_back(t);
  require(board.eof()&&!cards.empty());
  int budget=stoi(argv[2]),beam=stoi(argv[3]),plain=stoi(argv[4]);
  require(budget>0&&beam>=0&&(plain==0||plain==1));
  verify_board(cards,budget,beam,plain);
  string rest;
  require(!(cin>>rest)&&cin.eof()&&bool(cout));
}
