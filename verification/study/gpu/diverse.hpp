// More variety for self-play than the early policy diagnostic. No evaluation
// files, seeds or labels are used. No family ID is returned to a policy.
#pragma once
namespace practice {
using namespace sheep;

template<class T> void shuffle(std::vector<T>& v,Rng& r){
  for(int j=int(v.size())-1;j>0;--j)std::swap(v[j],v[r.below(j+1)]);
}
inline void tint(Level& l,Rng& r,int pattern){
  const int n=l.b.n,g=n/3,k=l.types;
  std::vector<int> colors(k),bag;
  for(int j=0;j<k;++j)colors[j]=j;
  shuffle(colors,r);
  const double angle=6.283185307*r.real(),slope=.02+.21*r.real();
  std::vector<std::pair<double,double>> spots(1+r.below(6));
  for(auto& p:spots){p.first=56*r.real();p.second=72*r.real();}
  const double radial=.06+.32*r.real();
  std::vector<std::pair<double,int>> order;
  for(int i=0;i<n;++i){
    auto p=l.b.pos[i];
    double where=-l.b.height[i]+r.real();
    if(pattern==0)where+=slope*(std::cos(angle)*p.x+std::sin(angle)*p.y);
    else if(pattern==1){
      double near=1000;
      for(auto [x,y]:spots)near=std::min(near,std::hypot(p.x-x,p.y-y));
      where+=radial*near;
    }
    order.emplace_back(where,i);
  }
  std::sort(order.begin(),order.end());
  if(pattern<2){
    const double scale=2+20*r.real();
    std::vector<int> groups;
    for(int j=0;j<g;++j)groups.push_back(colors[j%k]);
    shuffle(groups,r);
    std::vector<std::pair<double,int>> noisy;
    for(int i=0;i<n;++i){
      const double z=std::sqrt(-2*std::log(std::max(1e-12,r.real())));
      noisy.emplace_back(i+scale*z*std::cos(6.283185307*r.real()),groups[i/3]);
    }
    std::sort(noisy.begin(),noisy.end());
    for(auto [a,b]:noisy)bag.push_back(b);
  }else{
    const int sections=pattern==2?2:3+r.below(2);
    const int cut=4+r.below(k-7);
    int last=0;
    for(int j=0;j<sections;++j){
      const int first=pattern==2?(j?cut:0):j*k/sections;
      const int size=pattern==2?(j?k-cut:cut):k/2-1+r.below(6);
      const int end=j+1==sections?g:(j+1)*g/sections-5+r.below(11);
      std::vector<int> block;
      for(int h=0;h<end-last;h++)block.insert(block.end(),3,colors[(first+h%size)%k]);
      shuffle(block,r);bag.insert(bag.end(),block.begin(),block.end());last=end;
    }
    const int noise=pattern==2?r.below(3):r.below(19);
    for(int j=0;j<noise;++j){
      int a=r.below(n),b=r.below(n);std::swap(bag[a],bag[b]);
    }
  }
  if(int(bag.size())!=n)std::abort();
  l.type.resize(n);
  for(int i=0;i<n;++i)l.type[order[i].second]=bag[i];
}

inline Level diversified(Rng& r){
  const int k=r.below(4)?15:10+r.below(8);
  int shape=r.below(16);
  Level l=makeShape(r,k,shape<11?daily:shape<14?modern:classic);
  int mode=r.below(20);
  if(mode<2)dealEven(l,r);
  else if(mode<5)dealMixed(l,r);
  else if(mode<7)dealReal(l,r,4+32*r.real());
  else if(mode==7)dealOther(l,r,"seg",12+60*r.real());
  else if(mode==8)dealOther(l,r,"noise",.05+.55*r.real());
  else if(mode<11)dealOther(l,r,"all",4+30*r.real());
  else tint(l,r,(mode-11)%4);
  return l;
}
}
