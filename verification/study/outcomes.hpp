// Experimental observation split for the shared transposition table. Only
// consulted after the move: all newly played candidates are now public.
// Larger modes keep more distinctions, increasing sample requirements.
#pragma once
namespace sheep::outcomes {
inline const int mode=variations::get("STUDY_OBS",0);
inline const int layers=variations::get("STUDY_OBS_DEPTH",4);
inline const int warm=variations::get("STUDY_OBS_WARM",5);

inline uint64_t mix(uint64_t x){
  x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
  x=(x^(x>>27))*0x94d049bb133111ebull;
  return x^(x>>31);
}
inline uint64_t event(const Sim& sim,int start){
  auto& d=sim.d;
  uint64_t key=0;
  for(int k=start;k<d.nopen;++k){
    const int i=d.open[k];
    if(d.vis[i])continue;
    int t=d.type[i];
    const int reached=int(d.fr[t])+int(d.cnt[t]);
    uint64_t label;
    if(mode==1){
      if(reached<2)continue;
      label=d.cnt[t]==2?4:reached>=3?3:d.cnt[t]?2:1;
    }else if(mode==2){
      label=1+std::min(4,reached)*3+d.cnt[t]+15*(d.pk[t]>0);
    }else{
      label=t+1;
      if(mode>=4){
        const auto pos=sim.b.pos[i];
        label+=64ull*uint32_t(pos.x)+131072ull*uint32_t(pos.y);
      }
    }
    key+=mix(label+0xd01fd08587f12d9dull);
  }
  return key;
}
} // namespace sheep::outcomes
