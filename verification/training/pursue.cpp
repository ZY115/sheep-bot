// 无道具的状态价值微调。只在合成牌上跑，按固定的总轮数结束。
#include "threat.hpp"
#include "agency.hpp"
#define main unused_risk_main
#include "generate-risk.cpp"
#undef main
#include <cstring>
#include "net.hpp"
#include <thread>
#include <string>
#include <atomic>
#include <chrono>
#include "back.inc"
static constexpr Options::Weights learned={
#include "reveal-weights.inc"
};
static const Policy startPolicy=Policy::tuned();
static const Policy stablePolicy=Policy::sorted();
static inline float sigmoid(float x){return 1.f/(1.f+std::exp(-std::clamp(x,-24.f,24.f)));}
static Level sample(Rng& r,int mode=0){
  int T=mode==0||mode==3?11+r.below(7):15;
  const int which=r.below(10);
  Level l=makeShape(r,T,which<7?daily:which<9?modern:classic);
  if(!mode && !r.below(5))shorten(l,r);
  if(mode==1 || (!mode && !r.below(2)))dealEven(l,r);
  else{auto v=draw(l.b,T,r);l.type.assign(v.begin(),v.end());}
  if(!mode && !r.below(5)){
    int remain[MAXT]{};
    for(int t:l.type)remain[t]++;
    for(int j=0;j<T/2;j++){
      const int a=r.below(T), b=r.below(T);
      if(a==b || remain[a]<6)continue;
      const int at=r.below(l.b.n);int used=0;
      for(int x=0;x<l.b.n && used<3;x++){
        auto& t=l.type[(at+x)%l.b.n];
        if(t==a)t=b,++used;
      }
      remain[a]-=3;remain[b]+=3;
    }
  }
  return l;
}
struct Train {
  struct Stats {
    int n=0, hits=0, steps=0, diffs=0;
    double length=0, err1=0,err2=0,err0=0;
    void add(Stats k){
      n+=k.n; hits+=k.hits;steps+=k.steps;diffs+=k.diffs;
      length+=k.length; err1+=k.err1;err2+=k.err2;err0+=k.err0;
    }
  };
  struct Move{
    Rows rows;
    Net::Trace out;
    void evaluate(const Net& w){
      float acc[Net::D]{};
      for(int j=0;j<rows.n;j++)Eye::add(acc,w.emb[rows.id[j]]);
      w.run(acc,out);
    }
    void update(const Net& w,Net& g,float d0,float d1,float d2){
      float dy[Net::OUT]={d0,d1,d2,0},da[Net::D];
      back(w,out,dy,g,da);
      for(int e=0;e<rows.n;e++)Eye::add(g.emb[rows.id[e]],da);
    }
  };
  const Net& w;
  Net* grad;
  float scale;
  Stats& log;
  int policy=0;
  void play(uint64_t seed,int mode){
    Rng r{seed};
    Level l=sample(r,mode);
    State s=fresh(l);s.moves=s.shuffles=s.undos=0;
    look(l,s);
    const int T=l.types;
    const bool fixed=mode!=0;
    Sim sim(l.b, fixed||r.below(4)?startPolicy:stablePolicy);
    sim.load(s,std::vector<int8_t>(l.type.begin(),l.type.end()));sim.kinds=T;
    std::vector<Move> path;
    if(grad)path.reserve(l.b.n);
    Eye eye(&w,l.b,T);
    const bool noise=!fixed && !r.below(3);
    const float heat=noise?.15f:.052f;
    while(!sim.done()){
      int ids[MAXN],n=0;
      Eye::legal(sim,T,[&](int i){ids[n++]=i;});
      if(!n)break;
      if(grad || n>1)eye.look(sim);
      int best=0;
      if(n>1){
        float key[MAXN],top=-1e20;
        for(int i=0;i<n;i++){
          float y[4];eye.value(sim,ids[i],y);
          key[i]=policy==0?y[0]:policy==1?y[1]:policy==2?y[2]:.68f*y[0]+.27f*y[1]+.13f*y[2];
          if(key[i]>top)top=key[i],best=i;
        }
        if(!fixed && !r.below(9)){
          const float temp=r.below(6)?heat*2:.7f;
          float total=0;
          for(int i=0;i<n;i++)total+=key[i]=std::exp(std::clamp((key[i]-top)/temp,-40.f,0.f));
          auto choose=[&](){float z=float(r.real())*total;int j=0;while(j+1<n && (z-=key[j])>0)j++;return j;};
          int a=r.below(2)?best:choose(),b=choose();
          if(a==b && !r.below(3))b=r.below(n);
          if(a!=b){
            // 同一次抽样下，手牌、牌位、后续策略全部相同。只换第一个动作。
            const auto prev=sim.d;
            const int horizon=r.below(3)?MAXN:43;
            auto tryIt=[&](int x,Move& info){
              eye.after(sim,x,info.rows);info.evaluate(w);
              while(x>=0){
                if(!sim.step(x))std::abort();
                if(sim.done())return 1.f;
                if(prev.left-sim.d.left>=horizon)return .28f+.72f*Threat::estimate(sim);
                if(prev.left-sim.d.left<=13)x=Options(sim).best(learned);
                else if(!sim.best(x))break;
              }
              float d=float(prev.left-sim.d.left);
              return .42f*(1.f-std::exp(-.018f*d));
            };
            Move left,right;
            const float z=tryIt(ids[a],left);sim.d=prev;
            const float u=tryIt(ids[b],right);sim.d=prev;
            const float gap=(left.out.y[0]-right.out.y[0])-4.5f*(z-u);
            const float d=.8f*scale*std::clamp(gap,-5.f,5.f);
            left.update(w,*grad,d,0,0);right.update(w,*grad,-d,0,0);
            log.diffs++; log.err0+=gap*gap;
          }
          if(noise)best=choose();
        }
      }
      if(grad){
        auto& rec=path.emplace_back();
        eye.after(sim,ids[best],rec.rows);rec.evaluate(w);
      }
      if(!sim.step(ids[best]))std::abort();
    }
    bool won=sim.done()&&sim.d.slot==0;
    log.n++;log.hits+=won;log.length+=1.-double(sim.d.left)/l.b.n;
    if(!grad)return;
    float smooth=won,win=won;
    constexpr float lambda=.86f,step=.011f;
    for(int k=int(path.size())-1;k>=0;k--){
      auto& rec=path[size_t(k)];const float* p=rec.out.y;
      float a=sigmoid(p[1]),b=sigmoid(p[2]);
      log.steps++;log.err1+=(a-smooth)*(a-smooth);log.err2+=(b-win)*(b-win);
      rec.update(w,*grad,0,scale*(a-smooth),.6f*scale*(b-win));
      smooth=lambda*smooth+(1-lambda)*a;
      smooth=step+(1-step)*smooth;
      win=lambda*win+(1-lambda)*b;
    }
  }
};
int main(int argc,char**argv){
  if(argc<5)return 1;
  const int rounds=std::atoi(argv[1]),workers=std::atoi(argv[2]);
  const std::string folder=argv[4];
  auto net=std::make_unique<Net>();
  if(!net->load(argv[3]))return 2;
  if(rounds<=0){
    for(int policy=0;policy<4;policy++){
      for(int mode=1;mode<=3;mode++){
        Train::Stats log;
        Train trainer{*net,nullptr,0,log,policy};
        for(int i=0;i<-rounds;i++)trainer.play(1715849100ull+i,mode);
        std::printf("test %d %d %d/%d %.4f\n",policy,mode,log.hits,log.n,log.length/log.n);std::fflush(stdout);
      }
    }
    return 0;
  }
  Adam adam;
  auto avg=std::make_unique<Net>(*net);
  constexpr int games=6;
  const float scale=1.f/(workers*games*90);
  std::vector<std::unique_ptr<Net>> grads;
  for(int j=0;j<workers;j++)grads.push_back(std::make_unique<Net>());
  Train::Stats total;
  for(int i=0;i<rounds;i++){
    std::vector<Train::Stats> stats(workers);
    auto run=[&](int j){
      auto& g=grads[j]; std::memset(g.get(),0,sizeof(Net));
      Train pc{*net,g.get(),scale,stats[j],3};
      for(int k=0;k<games;k++)pc.play(11723956417ull+100003ull*i+j*games+k,0);
    };
    std::vector<std::thread> jobs;
    for(int j=1;j<workers;j++)jobs.emplace_back(run,j);
    run(0);for(auto& t:jobs)t.join();
    const double f=double(i)/rounds;
    float lr=float(.000093*std::min(1.,1.7*(1.-f)+.06));
    adam.step(*net,grads,lr);
    float alpha=std::max(.002f,1.f/(i+1));
    for(size_t k=0;k<Net::SIZE;k++)avg->raw()[k]+=alpha*(net->raw()[k]-avg->raw()[k]);
    for(auto& s:stats)total.add(s);
    if((i+1)%250==0){
      std::printf("%d %.6f %.6f %.6f %.6f %.6f\n",i+1,double(total.hits)/total.n,total.length/total.n,total.err0/total.diffs,total.err1/total.steps,total.err2/total.steps);std::fflush(stdout);total={};
    }
    if((i+1)%2500==0||i+1==rounds)save(*avg,(folder+std::to_string(i+1)+".bin").c_str());
  }
}
