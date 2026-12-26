// 暗牌只记为有待观察的机会。有图案的特征只读取槽、已亮牌以及能辨认的下层牌。
#pragma once
#include "core.hpp"
namespace sheep {
struct Options {
  static constexpr int D=256;
  using Weights=std::array<float,D>;
  const Sim& s;
  int h=1, phase=0, room=0;
  bool canHit=false;
  explicit Options(const Sim& v):s(v){
    const auto& d=s.d;
    for(int k=0;k<d.nopen;k++)h=std::max(h,s.b.height[d.open[k]]);
    for(int t=0;t<s.kinds;t++)canHit|=d.cnt[t]==2&&d.fr[t]>0;
    phase=d.nopen>=22?0:d.nopen>=13?1:2;
    room=d.slot<=1?0:d.slot<=3?1:d.slot==4?2:3;
  }
  template<class F> void attributes(int x,F add)const {
    const auto& b=s.b;const auto& d=s.d;
    const int t=d.type[x], c=d.cnt[t], a=std::min(3,int(d.fr[t])), p=std::min(2,int(d.pk[t]));
    const int available=std::min(3,c+a);
    const int target=(c*3+a-1)*3+p; // 0..26
    const auto& u=b.under[x];
    const int depth=b.height[x], amount=b.load[x]/5;
    const float ratio=float(depth)/h;
    add(4*target+room,1.f);
    add(108+3*(c*3+a-1)+phase,1.f);
    add(135+room,ratio);
    add(139+phase,ratio);
    add(142+phase,float(depth==h));
    add(145+available,ratio);
    add(149+room,float(amount)*.2f);
    add(153+phase,float(amount)*.2f);
    add(156+room,float(depth==1));
    add(160+available,float(u.empty()));
    int locked=0,soon=0,newly=0;
    for(int j:u){
      const int label=d.cls[j];
      if(!label){++locked;continue;}
      if(label==1){++newly;continue;}
      const int q=d.type[j], hold=q==t?(c+1)%3:d.cnt[q];
      const int future=std::min(3,d.fr[q]-(q==t)+hold);
      add(164+int(label==3)*12+4*hold+future,1.f); // 164..187
      if(label==2){
        ++soon;
        add(188+room*4+future,1.f);
        add(204+int(t==q)*4+future,1.f);
      }
    }
    if(newly){
      add(212+room,float(newly));
      add(216+phase,float(newly));
      add(219+available,float(newly));
      add(223+c,float(newly));
      add(226+phase,ratio);
      add(229+room,float(soon!=0));
    }
    add(233+room,float(locked));
    add(237+phase,float(soon));
    add(240+available,float(soon));
    add(244+phase,float(locked));
    add(247+room,float(soon+newly>1));
    add(251+room,float(u.size()>1));
  }
  float delta(const Weights& w,int x)const{
    float z=0;
    attributes(x,[&](int at,float v){z+=w[at]*v;});
    return z;
  }
  template<class F> void choices(const Weights& w,F yield)const{
    if(!canHit && s.d.slot>=CAP-1)return;
    s.scores([&](int i,float raw){
      if(i<0 || (canHit && raw<500))return;
      yield(i,(raw-(canHit?1000.f:0.f))*.25f+delta(w,i));
    });
  }
  int best(const Weights& w)const{
    int pick=-1;float top=-1e20f;
    choices(w,[&](int i,float q){if(q>top)top=q,pick=i;});
    return pick;
  }
};
}

