// A relative label for two options. No raw tile id, suit or order in a hand
// becomes a feature. The diagonal is a single special value.
#pragma once
#ifdef __CUDACC__
#define LINK_FN __device__ __forceinline__
#else
#define LINK_FN inline
#endif
namespace lane {
LINK_FN int relation(int a,int b,int opensA,int opensB,int dx,int dy,
                     bool together,bool connected,bool self){
  if(self)return 128;
  int edge=(a==b);
  edge|=((opensA>>b)&1)<<1;
  edge|=((opensB>>a)&1)<<2;
  edge|=int(together)<<3;
  edge|=int(dx*dx+dy*dy<=196)<<4;
  edge|=int(connected)<<5;
  edge|=int((opensA&opensB)!=0)<<6;
  return edge;
}
} // namespace lane
#undef LINK_FN
