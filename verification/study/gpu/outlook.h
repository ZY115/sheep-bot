// Exact bright-only inventory after an action; a second, explicitly
// optimistic projection also grants the dim cards with only that blocker.
// Compatible with both C++20 and NVRTC.
#pragma once
#ifdef __CUDACC__
#define PROOF_F __device__ __forceinline__
#else
#define PROOF_F inline
#endif
namespace lane {
constexpr int ProofFeatures=32;
struct Outlook {
  int occupied,captures,pairs,singles,sets,reset,loose,start,reach;
  int bridges,wants,duo,prep,saved,isolated,outs,shortage;
  PROOF_F bool possible()const{return start<=7-occupied;}
  PROOF_F int remaining()const{return possible()?occupied-reset:occupied;}
  PROOF_F int budget()const{return possible()?sets:0;}
};
PROOF_F Outlook outlook(const Stats& s,const Action& a,bool reveal){
  Outlook o{};
  o.start=8;
  o.occupied=s.slot+1-3*(s.held[a.type]==2);
  // s.types is the observed cardinality, not an upper bound on sparse
  // simulator indices. Empty entries contribute zero, including shortage.
  for(int t=0;t<K;++t){
    int shown=0;
    if(reveal){
      for(int j=0;j<a.n;++j)shown+=a.visible[j]&&a.blockers[j]==1&&a.label[j]==t;
    }
    const int c=(s.held[t]+(a.type==t))%3,free=s.free[t]-(a.type==t)+shown;
    const int total=free+c,wait=3-c;
    const int future=total+s.dim[t]-shown;
    o.sets+=total/3;
    if(total>=3){
      o.captures+=c==2;
      o.singles+=c==1;
      o.pairs+=c==0;
      o.reset+=c;
      if(wait<o.start)o.start=wait;
      if(wait<=7-o.occupied)o.reach+=free;
      o.saved+=(c==2&&free>=2);
    }else{
      o.loose+=c;
      o.isolated+=c*(future<3);
      o.prep+=c*(future>=3);
      if(total==2){
        ++o.bridges;o.wants+=c;
        o.duo+=c==2;
        o.outs+=wait<=7-o.occupied;
      }
    }
    o.shortage+=(3-future%3)%3;
  }
  return o;
}
PROOF_F void prospects(const Stats& s,const Action& a,float* x){
  const Outlook now=outlook(s,a,false),soon=outlook(s,a,true);
  const int hit=s.held[a.type]==2;
  x[0]=now.occupied/6.f;
  x[1]=hit||now.possible();
  x[2]=now.possible();
  x[3]=now.possible()?(7-now.occupied-now.start)/4.f:-.25f;
  x[4]=now.remaining()/6.f;
  x[5]=now.budget()/4.f;
  x[6]=now.loose/4.f;
  x[7]=now.captures*.5f;x[8]=now.singles*.5f;x[9]=now.pairs*.5f;
  x[10]=now.reach/8.f;x[11]=now.saved;
  x[12]=now.isolated/3.f;x[13]=now.prep*.5f;
  x[14]=now.bridges/6.f;x[15]=now.wants/4.f;
  x[16]=now.duo*.5f;x[17]=now.outs/4.f;
  x[18]=now.shortage/16.f;
  x[19]=hit&&!now.possible();
  x[20]=hit&&now.possible();
  x[21]=s.slot>=4&&!hit&&!now.possible();
  x[22]=now.budget()+hit>=2;
  x[23]=soon.possible()&&!now.possible();
  x[24]=soon.remaining()/6.f;
  x[25]=(soon.budget()-now.budget())*.5f;
  x[26]=soon.reach/8.f;
  x[27]=soon.captures*.5f;x[28]=soon.isolated/3.f;
  x[29]=soon.outs/4.f;
  x[30]=soon.budget()+hit>=2;
  x[31]=hit&&!soon.possible();
}
} // namespace lane
#undef PROOF_F
