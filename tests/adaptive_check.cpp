// 独立验证概率、风险、观察和库存边界。不读取真实关卡。
#include <cassert>
#include <bit>
#include <cmath>
#include "screen.hpp"
#include "tree.hpp"
#if SHEEP_ADAPTIVE >= 3
#include "networks.hpp"
#endif
using namespace sheep;

static Guess row(std::vector<int> types) {
  Guess g;
  for (int i=0; i<int(types.size()); ++i) g.b.pos.push_back({(i%8)*8, (i/8)*8, 1});
  g.b.build();
  g.s.type=std::move(types); g.s.gone.resize(g.s.type.size());
  return g;
}

static void posterior() {
  // 总共 9 张，两种图案各 3 或 6 张。见到两张 A、一张 B。
  // A 多的似然比 B 多 = (6*5*3)/(3*2*6) = 5/2。
  Guess g=row({0,0,1,-1,-1,-1,-1,-1,-1});
  Policy p=Policy::tuned(); Sim s(g.b,p); Dealer d(g,2,s); d.stock();
  assert(!d.odds.empty() && std::abs(d.odds[1]-5./7)<1e-10);
  int more=0; Rng r(1);
  for (int rep=0; rep<20000; ++rep) {
    int8_t pool[MAXN*2]; int n;
    d.fillPool(pool,n,r); assert(n==6);
    const int a=int(std::count(pool,pool+n,0))+2;
    assert(a==3 || a==6); more+=(a==6);
  }
  assert(std::abs(more/20000.-5./7)<.02);
  // 总量不均，均分假设已不可能。不能强行补出多余的牌。
  Guess h=row({0,0,0,0,0,0,0,-1,-1});
  Sim u(h.b,p); Dealer skew(h,2,u); skew.stock(); assert(skew.odds.empty());
  int8_t pool[MAXN*2]; int n;
  skew.fillPool(pool,n,r); assert(n==2 && !pool[0] && !pool[1]);
}

// 枚举所有总量分配，按逐张不放回抽样的概率计算参考值。
// 检查动态规划给每一整条抽样路径分配的概率，包含某些图案必须多一组的情况。
static void posteriorReference() {
  Rng rng(7831961);
  auto p=Policy::tuned();
  int tested=0;
  for(int kinds=2;kinds<=6;kinds++)for(int extra=1;extra<kinds;extra++)
  for(int lo:{0,3,6})for(int trial=0;trial<20;trial++){
    std::vector<int> tiles;
    for(int t=0;t<kinds;t++)for(int i=0;i<lo+3*(t<extra);i++)
      tiles.push_back(rng.below(3)?t:UNKNOWN);
    auto g=row(tiles);
    Sim sim(g.b,p);
    Dealer d(g,kinds,sim);
    d.stock();
    assert(!d.odds.empty() && d.groups%kinds==extra);
    double sum=0, w[64]{};
    for(int mask=0;mask<(1<<kinds);mask++)if(std::popcount(unsigned(mask))==extra){
      w[mask]=1;
      for(int t=0;t<kinds;t++)
        for(int j=0;j<d.seen[t];j++)w[mask]*=std::max(0,lo+3*((mask>>t)&1)-j);
      sum+=w[mask];
    }
    assert(sum>0);
    for(int mask=0;mask<(1<<kinds);mask++)if(std::popcount(unsigned(mask))==extra){
      double got=1;
      int k=extra;
      for(int t=0;t<kinds;t++){
        double q=d.odds[size_t(t*(extra+1)+k)];
        assert(q>=0 && q<=1);
        if(mask&(1<<t))got*=q,k--;
        else got*=1-q;
      }
      assert(k==0 && std::abs(got-w[mask]/sum)<1e-10);
    }
    ++tested;
  }
  assert(tested==900);
}

static void evidence() {
  Guess g;
  for(int tier=1;tier<=15;tier++)for(int x=0;x<8;x++){
    g.b.pos.push_back({8*x,0,tier});g.s.type.push_back(tier-1);
  }
  g.b.build(); g.s.gone.resize(g.s.type.size());
  auto scores=[&](int x,int y){ return Spacing::Map(g,{x,y},true).fit(); };
  assert(scores(0,0)[0]>5.);
  const auto first=scores(1,-1);
  for(int& t:g.s.type)t=(t+3)%15;
  assert(scores(1,-1)==first);
  Budget b; b.adapt=BELIEF; b.neat=.1;
  Spacing model({g},b);
  double sum=0; for(auto& h:model.model) { assert(h.weight>=0);sum+=h.weight; }
  assert(model.mass>0 && std::abs(sum-model.mass)<1e-9);
  assert(model.model.front().weight/model.mass<.01);
  b.adapt=INFO;
  assert(Spacing({g},b).model.empty());
  b.adapt=BELIEF;
  auto p=Policy::tuned(); Sim sim(g.b,p);
  for(int i=0;i<24;i++)g.s.type[size_t(i)]=UNKNOWN;
  Dealer d(g,15,sim); Rng r(777); model.sample(d,8,b,r);
  assert(d.many==8 && d.hid.size()==24);
  for(int rep=0;rep<20;++rep){
    d.deal(sim,r);
    std::array<int,15> count{};
    for(size_t i=0;i<g.s.type.size();i++){
      const int t=sim.d.type[i]; assert(t>=0&&t<15); ++count[size_t(t)];
      if(g.s.type[i]>=0)assert(t==g.s.type[i]);
    }
    for(int n:count)assert(n%3==0);
  }
}

static void change_point() {
  Dealer::Seen blend,split;
  for(int layer=1;layer<=20;layer++)for(int j=0;j<6;j++){
    blend.add(layer,j); split.add(layer,j+(layer>10?6:0));
  }
  split.sort();blend.sort();
  Change shift(split);
  assert(!Change(blend).level);
  assert(shift.level==11 && shift.reliability>.999);
  for(int t=0;t<12;t++){
    assert(shift.upper[t]==(t>=6));
    assert((shift.pref[t]>0)==(t>=6));
  }
  auto g=row({0,1,2,3,4,5,6,7,8,9,10,11});
  for(int j=0;j<36;j++){
    int x=j%6;
    g.b.pos.push_back({8*x,24,1+j/6});
    g.s.type.push_back(UNKNOWN);g.s.gone.push_back(false);
  }
  g.b.build();
  auto p=Policy::sorted(); Sim sim(g.b,p); Dealer d(g,12,sim); Rng r(101);
  assert(shift.allocate(d,r) && d.profile.size()==12);
  assert(std::accumulate(d.profile.begin(),d.profile.end(),0)==int(d.hid.size()));
  for(int i=0;i<12;i++)assert(d.profile[i]>=0 && (1+d.profile[i])%3==0);
  d.study(8,.65f,false,r);
  for(int j=0;j<20;j++){
    d.deal(sim,r);
    for(int i=0;i<12;i++)assert(sim.d.type[i]==i);
    for(int i=0;i<12;i++)
      assert(std::count(sim.d.type,sim.d.type+g.b.n,i)==1+d.profile[i]);
  }
}

static void unseen() {
  // 标签任意互换。相同的可见图案和遮挡关系必须得到完全相同的评估。
  auto g=row({1,2,2,3,0,0});
  for(int i=0;i<6;i++){
    g.b.pos.push_back({8*i,0,0});g.s.type.push_back(UNKNOWN);g.s.gone.push_back(false);
  }
  g.b.build();
  auto p=Policy::tuned();
  Sim a(g.b,p),b(g.b,p);
  a.load(g.s,{1,2,2,3,0,0,1,1,2,3,3,0});
  b.load(g.s,{1,2,2,3,0,0,0,1,3,1,2,3});
  assert(a.d.nopen==6 && b.d.nopen==6);
  assert(Threat::inputs(a)==Threat::inputs(b));
  assert(Threat::estimate(a)==Threat::estimate(b));
  int u,v; assert(a.best(u) && b.best(v) && u==v);
  // 必须到翻牌之后，观察才会产生分歧。
  assert(a.step(0) && b.step(0));
  assert(a.d.fr[1]!=b.d.fr[1]);
}

static void losses() {
  Trial t; t.n=6; t.outcome={1.f,.6f,.8f,0.f,.9f,.7f};
  assert(std::abs(t.tail()-.2)<1e-6);
  Trial q; q.n=2; q.see(-.4); q.see(.8);
  assert(std::abs(q.information()-.2)<1e-9);
  Trial pass; pass.n=2; pass.see(.2);pass.see(.4);
  assert(std::abs(pass.information())<1e-10);
  // 六格占满，没有牌能消。禁止虚构移出后再把它算作通过。
  auto g=row({5,6});
  g.s.bar={0,1,2,3,4};
  auto p=Policy::tuned(); Sim sim(g.b,p);sim.load(g.s,{5,6});
  Budget b; b.adapt=RISK; b.rollouts=10;
  std::vector<Candidate> opts={{0,.5f},{1,.5f}};
  Tree tree(b,opts); Tree::Trail trail;
  Tree::enter(trail,tree.root); Tree::enter(trail,tree.child(0));
  auto result=tree.simulate(sim,{0,1},nullptr,0,trail);
  assert(!result.second && result.first<1.);
  assert(sim.d.slot==6 && sim.d.left==1 && !sim.d.moves && !sim.d.nout);
}

static void switches() {
  Budget b; Law law; View v;
  law.sure=true; law.groups=91; law.slack=3;
  enableAdaptive(v,15,b,law); assert(b.adapt==ADAPT_ALL && law.flexible);
#if SHEEP_ADAPTIVE >= 3
  auto models=std::make_unique<Networks>();
  assert(models->pick(b)==&models->blind);
#endif
  assert(b.blindMode && law.blindMode && !law.sure && !law.groups && !law.slack);
  auto g=row({0,1,1,2,2,3});
  auto gs=Blind::infer([&](const Law& fresh) {
    assert(fresh.blindMode && !fresh.sure && !fresh.groups);
    return std::vector<Guess>{g};
  },15,law,b);
  assert(!gs.empty() && !b.real && !b.phase && !law.sure);
  enableAdaptive(v,15,b,law,INFO); assert(b.adapt==INFO && !law.flexible);
#if SHEEP_ADAPTIVE >= 3
  assert(models->pick(b)==&models->original);
#endif
  for(int* inventory:{&v.moves,&v.shuffles,&v.undos,&v.out[1]}) {
    *inventory=1; enableAdaptive(v,15,b,law); assert(!b.adapt && !law.flexible && !law.blindMode); *inventory=0;
#if SHEEP_ADAPTIVE >= 3
    assert(models->pick(b)==&models->original);
#endif
  }
  v.mixed=true; enableAdaptive(v,15,b,law); assert(!b.adapt);
  v.mixed=false; enableAdaptive(v,5,b,law); assert(!b.adapt);
  v.hidden=0; enableAdaptive(v,15,b,law); assert(!b.adapt);
}

static void drySteps() {
  auto p=Policy::sorted(),q=Policy::tuned();
  int tested=0;
  for(int i=0;i<96;i++){
    Rng r(71263412ull+uint64_t(i));
    auto l=makeShape(r,10+i%9,i%3?daily:modern);
    if(i%2)dealEven(l,r);else dealMixed(l,r);
    auto state=fresh(l);look(l,state);
    Sim normal(l.b,i%2?p:q),fast(l.b,i%2?p:q);
    std::vector<int8_t> tiles(l.type.begin(),l.type.end());
    normal.load(state,tiles);fast.load(state,tiles);
    while(!normal.done()){
      int x=-1,y=-1;
      const bool can=normal.best(x);
      assert(fast.best(y)==can && x==y);
      if(!can)break;
      assert(normal.step(x) && fast.dryStep(x));
      auto& a=normal.d;auto& b=fast.d;
      assert(a.slot==b.slot && a.left==b.left && a.nopen==b.nopen);
      assert(std::equal(a.open,a.open+a.nopen,b.open));
      assert(std::equal(a.cnt,a.cnt+normal.kinds,b.cnt));
      assert(std::equal(a.fr,a.fr+normal.kinds,b.fr));
      assert(std::equal(a.uns,a.uns+normal.kinds,b.uns));
      assert(Threat::inputs(normal)==Threat::inputs(fast));
      ++tested;
    }
  }
  assert(tested>5000);
  auto verify=[&](std::vector<int> bar,std::vector<int> tiles,bool expected){
    Guess g=row(tiles);g.s.bar=bar;
    Sim sim(g.b,p);sim.load(g.s,std::vector<int8_t>(tiles.begin(),tiles.end()));
    assert(sim.openFinish()==expected);
  };
  verify({0,1,2,3,4},{0,0,1,1,2,2,3,3,4,4},true);
  verify({0,1,2,3,4,5},{0,0,1,1,2,2,3,3,4,4,5,5},false);
  verify({0,0,1,2,3,4},{0,1,1,2,2,3,3,4,4},true);
  verify({0,0},{1},false);
}


// 明牌收尾的独立参考。每种图案有 0..2 张在槽里、0..4 张在桌上。
// 依次尝试所有合法选择，一步会令索引变小，按索引递增即可取得已知答案。
static void openReference() {
  const auto p=Policy::tuned();
  const auto g=row({0});
  Sim sim(g.b,p);
  sim.load(g.s,{0});
  sim.kinds=4;
  std::vector<char> solvable(15*15*15*15);
  for(int code=0;code<int(solvable.size());code++){
    auto& d=sim.d;
    d.left=d.slot=0;
    for(int t=0,k=code;t<4;t++,k/=15){
      d.slot+=(d.cnt[t]=int8_t(k%3));
      d.left+=(d.fr[t]=int8_t(k%15/3));
    }
    if(d.slot>=CAP)continue;
    d.nopen=d.left;
    bool win=code==0;
    for(int t=0,unit=1;t<4;t++,unit*=15){
      if(!d.fr[t])continue;
      bool clear=d.cnt[t]==2;
      if(!clear && d.slot==CAP-1)continue;
      int after=code-(clear?5:2)*unit;
      assert(after>=0 && after<code);
      win|=bool(solvable[after]);
    }
    solvable[code]=char(win);
    assert(sim.openFinish()==win);
  }
}

int main(){
  drySteps();openReference();posterior();posteriorReference();
  evidence();change_point();unseen();losses();switches();
}
