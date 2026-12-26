// 相差一层究竟有多远，按这几层的牌数估计。宽度不确定，同时考虑四种宽度。
#pragma once
namespace sheep {
// 比较所有同面牌对在投影轴上的间距和随机排列的期望。
// 共享牌的样本并不独立，用温度系数降低过度自信的风险。
// 权重是复合似然近似。随机模型也参加竞争，不强求存在聚集。
struct Spacing {
  static constexpr int B = 251;
  static constexpr int K = 4;
  static constexpr double sigma[K]={5.5,10.,18.,31.};
  struct Map {
    int all[B]{}, seen[B]{}, same[B][MAXT]{}, count[MAXT]{};
    int at[B]{}, active=0, m=0;
    int mid[B]{};
    Map(const Guess& g, Dealer::Axis a, bool describe){
      auto put=[&](int h, int t) {
        ++all[h];
        if (describe && t>=0 && t<MAXT) {
          ++count[t];++same[h][t];++seen[h];++m;
        }
      };
      auto col=[&](const Pos& p,int z){
        return std::clamp(z+32+int(std::round(double(a.x*(p.x-28)+a.y*(p.y-36))/16)),1,250);
      };
      for(size_t i=0; i<g.s.type.size(); ++i)
        put(col(g.b.pos[i],g.b.height[i]),g.s.type[i]);
      for(size_t i=0; i<g.past.size() && i<g.pastAt.size(); ++i)
        put(col(g.pastAt[i],g.past[i][1]),g.past[i][0]);
      int n=0;
      for(int h=1;h<B;h++){
        mid[h]=n+all[h]/2;
        n+=all[h];
        if(seen[h])at[active++]=h;
      }
    }
    std::array<double,K> fit(double scale=1.) const {
      std::array<double,K> ans{};
      if(m<24)return ans;
      constexpr int MAXD=192;
      int total[MAXD+1]{}, match[MAXD+1]{}, possible=0;
      for (int c:count) possible+=c*(c-1)/2;
      const double pairs=m*(m-1)*.5;
      const double p=std::clamp(possible/pairs,.01,.8);
      for(int i=0;i<active;i++){
        const int h=at[i];
        total[0]+=seen[h]*(seen[h]-1)/2;
        for(int c:same[h])match[0]+=c*(c-1)/2;
        for(int j=0;j<i;j++){
          const int z=at[j],d=std::min(MAXD,mid[h]-mid[z]);
          total[d]+=seen[h]*seen[z];
          int together=0;
          for(int t=0;t<MAXT;t++)together+=same[h][t]*same[z][t];
          match[d]+=together;
        }
      }
      static const auto amplitude=[](){
        std::array<std::array<double,MAXD+1>,K> tab{};
        for(int k=0;k<K;k++) for(int d=0;d<=MAXD;d++)
          tab[k][d]=std::exp(-d*d/(4*sigma[k]*sigma[k]))/(1.772453851*sigma[k]);
        return tab;
      }();
      for(int k=0;k<K;k++){
        double avg=0;
        for(int d=0;d<=MAXD;d++) avg+=total[d]*amplitude[k][d];
        avg/=pairs;
        for(int d=0;d<=MAXD;d++)if(total[d]){
          const double q=std::clamp(p+scale*(1-p)*(amplitude[k][d]-avg),p*.15,.98);
          ans[k]+=match[d]*std::log(q/p)+(total[d]-match[d])*std::log((1-q)/(1-p));
        }
      }
      return ans;
    }
  };
  struct Hypothesis{Dealer::Axis axis;double weight,width;};
  std::vector<Hypothesis> model;
  double mass=0;
  Spacing(const std::vector<Guess>& gs,const Budget& bud) {
    if (gs.empty() || !(bud.adapt & BELIEF) || bud.real || bud.neat>.66) return;
    model.push_back({{0,0},0.,0.});
    const int n=std::min(int(gs.size()),3);
    double top=0;
    for(int x=-2;x<=2;x++)for(int y=-2;y<=2;y++){
      Dealer::Axis axis{x,y};
      std::array<double,K> ll{};
      for(int j=0;j<n;j++){
        const auto scores=Map(gs[j*gs.size()/n],axis,true).fit(.85);
        for(int k=0;k<K;k++)ll[k]+=scores[k]/n;
      }
      const bool vertical=(!x&&!y);
      for(int k=0;k<K;k++){
        const double lp=std::log((vertical?.5+bud.neat*3:.9/24)/K)+.70*ll[k];
        model.push_back({axis,lp,sigma[k]});
        top=std::max(top,lp);
      }
    }
    for(auto& h:model)mass+=h.weight=std::exp(h.weight-top);
  }
  void sample(Dealer& d,int copies,const Budget& bud,Rng& r)const{
    if (model.empty()){ d.study(copies,float(bud.neat),bud.real,r);return; }
    d.stock();
    double draw = r.real()*mass;
    for(auto& spec:model) if((draw-=spec.weight)<=0){
      if(!spec.width)return;
      Dealer::Axis a=spec.axis;
      uint8_t remap[B]{};
      const Map map(d.g,a,false);
      for(int i=1;i<B;i++)remap[i]=uint8_t(std::clamp(1+int(std::round(2.*map.mid[i]/spec.width)),1,250));
      a.rank=remap;
      d.study(copies,.5f,false,r,a);
      return;
    }
  }
};
}

