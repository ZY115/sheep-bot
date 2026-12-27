// Independent exhaustive game tree. A move is one visible tap. Branch
// on a symbol only on the actual reveal, for either pile or a deep one.
#include "screen.hpp"
#include "gpu/cascade.hpp"
#include <iostream>
#include <stdexcept>
#include <random>

namespace {
using lane::Cascade;
using lane::Frontier;
using Mask=unsigned;
struct Game {
  int types=0,n=0,cap=0,credit=0,room=0,end=0,mass=0;
  int bar[8]{},weight[8]{},symbol[14]{};
  Mask parent[14]{},visible=0,heads=0,deep=0;
  // Optional slot-specific distribution. Row 0 for X, rows 1..k+1 for
  // Y after any X, including the case where nothing appeared.
  bool custom=false;
  int rates[14][9][8]{};
  std::vector<int> memo;
  int stop()const{return 2*types+1;}
  // 0 unknown, 1..k available, k+1..2k used, 2k+1 disabled
  struct Tray {
    int held[8]{},groups=0,slot=0,paid=0;
    bool legal(int t)const{return slot<6||held[t]==2;}
  };
  Tray state(Mask m,int x,int y){
    Tray q;
    for(int t=0;t<types;++t)q.held[t]=bar[t];
    for(int i=0;i<n;++i)if(m>>i&1)++q.held[symbol[i]];
    for(int token:{x,y})if(token>types&&token!=stop())++q.held[token-1-types];
    for(int t=0;t<types;++t){
      int c=q.held[t];
      q.paid+=c>=3?bar[t]:0;
      q.groups+=c/3;q.slot+=q.held[t]=c%3;
    }
    if(q.slot>6||q.groups>cap)throw std::logic_error("invalid reference position");
    return q;
  }
  bool legal(const Tray& q,Mask m,int i)const{
    return (visible>>i&1)&&!(m>>i&1)&&!(parent[i]&~m)&&q.legal(symbol[i]);
  }
  int reveal(Mask m,int x,int head){
    int z=0;
    int row=x==stop()?types+1:x>types?x-types:x;
    for(int t=0;t<types+custom;++t){
      int w=custom?rates[head][row][t]:weight[t];
      int face=t==types?stop():t+1;
      if(w)z+=w*(x?solve(m,x,face):solve(m,face,0));
    }
    return z;
  }
  int action(Mask m,int x,int y,int i){
    m|=1u<<i;
    if((heads>>i&1)&&!y)return reveal(m,x,i);
    return solve(m,x,y);
  }
  int solve(Mask m,int x,int y){
    int& ans=memo[(m*(stop()+1)+x)*(stop()+1)+y];
    if(ans>=0)return ans;
    Tray q=state(m,x,y);
    ans=8*q.groups+credit*q.paid+room*(6-q.slot)+end*(q.groups==cap);
    if(!x)ans*=mass;
    if(!y)ans*=mass;
    if(q.groups<cap){
      for(int i=0;i<n;++i)if(legal(q,m,i))ans=std::max(ans,action(m,x,y,i));
      if(x>0&&x<=types&&q.legal(x-1)){
        int pick=(!y&&(m&deep))?reveal(m,x+types,std::countr_zero(m&deep)):solve(m,x+types,y);
        ans=std::max(ans,pick);
      }
      if(y>0&&y<=types&&q.legal(y-1))ans=std::max(ans,solve(m,x,y+types));
    }
    return ans;
  }
};
}

int main(int argc,char** argv){
  int total=argc>1?std::stoi(argv[1]):1000;
  std::mt19937 gen(701663513);
  long long count=0,supported=0,gain=0,nodes=0,limits=0,one=0,better=0,changed=0;
  for(int id=0;id<total;++id){
    Game b;
    Frontier f;
    b.types=2+gen()%5;b.n=f.size=3+gen()%8;
    b.cap=1+gen()%4;
    b.credit=id%4==0?0:id%4==1?16:1;
    b.room=id%3?0:gen()%5;
    b.end=id%5?0:gen()%65;
    int held=std::min(int(gen()%7),b.types*2);
    while(f.occupied<held){
      int t=gen()%b.types;
      if(f.bar[t]>=2)continue;
      ++f.occupied;++f.bar[t];++b.bar[t];
    }
    for(int i=0;i<b.n;++i){
      int t=b.symbol[i]=gen()%b.types;
      if(i>1&&id%3)for(int j=0;j<i;++j)if(gen()%(3+id%9)==0)b.parent[i]|=1u<<j;
      bool seen=i<2||id%4||gen()%7;
      if(seen)b.visible|=1u<<i;
      if(seen&&!b.parent[i]&&(!i||gen()%3==0)){
        b.heads|=1u<<i;
        if(gen()%2==0)b.deep|=1u<<i;
      }
      f.add(i,t,b.parent[i],seen);
    }
    for(int t=0;t<b.types;++t){
      b.weight[t]=id%4?gen()%11:1;b.mass+=b.weight[t];
    }
    if(!b.mass)++b.mass,++b.weight[0];
    b.memo.assign((1u<<b.n)*(b.stop()+1)*(b.stop()+1),-1);
    Cascade::Law scenario;
    b.custom=argc>2&&std::string(argv[2])=="conditional";
    if(b.custom){
      b.mass=scenario.mass=1+gen()%51;
      for(int i=0;i<b.n;++i)if((b.heads>>i)&1){
        scenario.data[i]=std::make_unique<Cascade::Law::Head>();
        for(int r=0;r<=b.types+1;++r)for(int k=0;k<b.mass;++k){
          int t=gen()%(b.types+1);
          ++b.rates[i][r][t];++scenario.data[i]->value[r][t];
        }
      }
    }
    auto rates=b.custom?&scenario:nullptr;
    auto engine=std::make_unique<Cascade>(f,b.heads,b.deep,b.types,b.cap,b.credit,500000,b.weight,b.room,b.end,rates);
    auto small=std::make_unique<Cascade>(f,b.heads,b.deep,b.types,b.cap,b.credit,1+int(gen()%41),b.weight,b.room,b.end,rates);
    lane::Peek previous(f,b.heads,b.types,b.cap,b.credit,500000,b.weight);
    int old=-1,best=-1,chosen=-1;
    auto start=b.state(0,0,0);
    for(int i=0;i<b.n;++i)if(b.legal(start,0,i)){
      ++count;
      auto z=engine->choice(i);
      int kw=b.action(0,b.stop(),b.stop(),i);
      int ex=b.action(0,0,0,i);
      if(engine->p.stop||z.known!=kw||z.expected!=ex){
        std::cerr<<"failed "<<id<<" n "<<b.n<<" k "<<b.types<<" heads "<<b.heads<<" deep "<<b.deep
          <<" slot "<<held<<" horizon "<<b.cap<<" first "<<i<<" known "<<z.known<<" vs "<<kw
          <<" expected "<<z.expected<<" vs "<<ex<<std::endl;
        return 2;
      }
      gain+=z.expected>kw*b.mass*b.mass;
      best=std::max(best,ex);
      if(!b.custom&&!b.room&&!b.end){
        int prev=previous.choice(i).shared*b.mass;
        if(previous.stop||prev>ex)return 3;
        ++one;better+=ex>prev;
        if(prev>old){old=prev;chosen=ex;}
      }
      if(!small->p.stop){
        auto w=small->choice(i);
        if(small->p.stop)++limits;
        else if(w.known!=kw||w.expected!=ex)return 4;
      }
    }
    changed+=chosen>=0&&chosen<best;
    nodes+=engine->p.nodes;supported+=best>=0;
  }
  std::cout<<total<<" trials "<<supported<<" supported "<<count<<" actions "<<gain<<" versus visible "
    <<better<<" improved out of "<<one<<" single-head controls "<<changed<<" single-head ties or reversals "
    <<nodes<<" nodes "<<limits<<" budget exits"<<std::endl;
}
