// 用相同的模拟牌面比较两种行动。无道具，遇到第一次卡死即停止。
#include "threat.hpp"
#include "agency.hpp"
#define main generate_samples
#include "generate-risk.cpp"
#undef main
#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>
using W=Options::Weights;
struct Pair {
  float a,b;
  double grad;
  double same;
};
struct Score {
  int wins=0;double mean=0;int n=0;
  Score& operator+=(const Score& q){wins+=q.wins;mean+=q.mean;n+=q.n;return *this;}
};
static Level board(Rng& r,int even=0){
  const int T=even==1?15:even==2?15:10+r.below(8), shape=r.below(10);
  Level l=makeShape(r,T,shape<7?daily:shape<9?modern:classic);
  if(!even&&r.below(5)==0)shorten(l,r);
  if(even==1 || (even==0&&r.below(2)))dealEven(l,r);
  else { auto v=draw(l.b,T,r); l.type.assign(v.begin(),v.end());}
  return l;
}
static const auto tuned=Policy::tuned(),sorted=Policy::sorted();
static Score test(const W* w,uint64_t seed,int N,int mode,const Policy& p){
  Score sum;
  for(int i=0;i<N;i++){
    Rng r{seed+uint64_t(i)};
    auto l=board(r,mode);
    State s=fresh(l);look(l,s);Sim sim(l.b,p); sim.load(s,std::vector<int8_t>(l.type.begin(),l.type.end()));sim.kinds=l.types;
    while(!sim.done()){
      int x=-1;
      if(!w){if(!sim.best(x))break;}
      else{x=Options(sim).best(*w);if(x<0)break;}
      if(!sim.step(x))std::abort();
    }
    ++sum.n;sum.mean+=1.-double(sim.d.left)/l.b.n;sum.wins+=sim.done()&&!sim.d.slot;
  }
  return sum;
}
struct Delta {
  W grad{}; int n=0, wins=0, games=0, mistakes=0;
  double progress=0,error=0,total=0;
};
static void example(Delta& dst,const W& params,uint64_t seed,int iteration){
  Rng r{seed};
  auto l=board(r);
  State s=fresh(l);look(l,s);
  Sim sim(l.b,sorted);sim.load(s,std::vector<int8_t>(l.type.begin(),l.type.end()));sim.kinds=l.types;
  const bool greedy=r.below(4)>0;
  bool plain=iteration<500 || !r.below(3);
  auto next=[&](){
    if(plain){int k;return sim.best(k)?k:-1;}
    return Options(sim).best(params);
  };
  while(!sim.done()){
    Options q(sim);
    int m=0,choice=-1;
    int tile[MAXN];float sc[MAXN],top=-1e20;
    q.choices(params,[&](int x,float score){
      tile[m]=x;sc[m]=score;
      if(score>top)top=score,choice=m;
      ++m;
    });
    if(choice<0)break;
    if(m>1 && r.below(13)==0){
      const float heat= r.below(5)==0 ? 1.8f:.63f;
      float sum=0;
      for(int j=0;j<m;j++){sc[j]=std::exp(std::max(-30.f,(sc[j]-top)/heat));sum+=sc[j];}
      auto choose=[&](){double z=r.real()*sum;int at=0;while(at+1<m && (z-=sc[at])>0)at++;return at;};
      const int first=choose(),alt=choose();
      if(first==alt){if(!sim.step(tile[choice]))std::abort();continue;}
      const auto save=sim.d;
      const int h= r.below(3)?MAXN:52;
      auto score=[&](int x){
        for(int i=0;i<h;i++){
          if(x<0)return .32f*i/std::max(1,std::min(h,save.left));
          if(!sim.step(x))std::abort();
          if(sim.done())return 1.f;
          if(i+1<h)x=next();
        }
        return .32f+.68f*Threat::estimate(sim);
      };
      const float a=score(tile[first]);sim.d=save;
      const float b=score(tile[alt]);sim.d=save;
      if(a!=b){
        const double pred=0.5;
        const float weight=std::abs(a-b);
        const float diff=(a-b)/heat;
        dst.error+=pred*weight;dst.total+=weight;dst.mistakes+=a<b;dst.n++;
        q.attributes(tile[first],[&](int k,float v){dst.grad[k]+=v*diff;});
        q.attributes(tile[alt],[&](int k,float v){dst.grad[k]-=v*diff;});
      }
      if(!greedy && !r.below(2))choice=alt;
    }
    if(!sim.step(tile[choice]))std::abort();
  }
  if(greedy) {
    dst.games++;dst.wins+=sim.done()&&!sim.d.slot;
    dst.progress+=1.-double(sim.d.left)/l.b.n;
  }
}
static void print(const std::string& f,const W& w){
  std::ofstream out(f);
  out<<"// 合成局面上的成对行动比较\n";
  for(size_t j=0;j<w.size();j++)out<<std::setprecision(7)<<std::scientific<<w[j]<<"f,"<<((j%8==7)?"\n":" ");
}
int main(int argc,char** argv){
  if(argc!=4)return 1;
  const int iters=std::atoi(argv[1]), batch=std::atoi(argv[2]);
  const std::string prefix=argv[3];
  W w={},mu={},v={},ema={};
  int ng=0,nw=0;double np=0;
  Delta total;
  for(int i=1;i<=iters;i++){
    Delta part;
    for(int k=0;k<batch;k++)example(part,w,9581933411ull+uint64_t(i*batch+k),i);
    for(int t=0;t<Options::D;t++){
      const double g=part.grad[t]/double(batch);
      mu[t]=float(.9*mu[t]+.1*g);
      v[t]=float(.999*v[t]+.001*g*g);
      double rate=.0045*std::min(1.,(1.-double(i)/iters)*2+.05);
      w[t]+=float(rate*(mu[t]/(std::sqrt(v[t])+.003)-.036*w[t]));
      ema[t]=float(.99*ema[t]+.01*w[t]);
    }
    ng+=part.games;nw+=part.wins;np+=part.progress;
    total.n+=part.n; total.mistakes+=part.mistakes;
    if(i%250==0){
      std::cout<<i<<" "<<double(nw)/ng<<" "<<np/ng<<" "<<double(total.mistakes)/total.n<<" "<<total.n<<std::endl;
      ng=nw=0;np=0;total={};
    }
    if(i%2500==0 || i==iters)print(prefix+"-"+std::to_string(i)+".inc",ema);
  }
  if(iters<100)return 0;
  for(int mode=0;mode<=2;mode++){
    for(int j=0;j<3;j++){
      const auto score=test(j==2?&ema:nullptr,1794006097ull+mode*20000,5000,mode,j?sorted:tuned);
      std::cout<<"check "<<mode<<" "<<j<<" "<<score.wins<<"/"<<score.n<<" "<<score.mean/score.n<<std::endl;
    }
  }
}
