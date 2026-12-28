// Reweight the immediate frontier of a *sampled* assignment. Draw from
// the network without replacement and couple to the sample by swaps.
// Every sampled layout retains its exact suit inventory, including triples.
#pragma once
#include "density.hpp"

namespace face {
struct Entry {
  int offset;
  Scores probability;
};
struct Assignment {
  std::vector<Entry> entries;
  int kinds=0;
  float fraction=0;
  template<class Generator>
  void apply(int8_t* bag,int length,Generator rng)const{
    if(entries.empty()||rng.real()>=fraction)return;
    // For each suit the list contains exactly its unassigned offsets.
    // Reverse positions make a swap or a reservation O(1).
    int head[T],count[T]={},initial[T];
    int16_t cells[sheep::MAXN],index[sheep::MAXN];
    for(int i=0;i<length;++i)++count[int(bag[i])];
    int next=0;
    for(int t=0;t<kinds;++t){
      head[t]=next;initial[t]=count[t];next+=count[t];count[t]=0;
    }
    for(int i=0;i<length;++i){
      int t=int(bag[i]),at=head[t]+count[t]++;
      cells[at]=int16_t(i);index[i]=int16_t(at);
    }
    const int n=int(entries.size()),start=rng.below(n);
    for(int j=0;j<n;++j){
      const auto& e=entries[(start+j)%n];
      const int i=e.offset,old=bag[i];
      // Reduce the weight of a depleted suit as earlier assignments use
      // it up. Cases with no remaining supply get exactly zero mass.
      double total=0,prefix[T];
      for(int t=0;t<kinds;++t){
        if(count[t])total+=double(e.probability[t])*count[t]/initial[t];
        prefix[t]=total;
      }
      if(total<=0)continue;
      const double u=rng.real()*total;
      int t=0;while(t<kinds&&u>=prefix[t])++t;
      if(t>=kinds)t=old;
      const int src=index[i];
      const int last=head[old]+(--count[old]);
      const int tail=cells[last];cells[src]=int16_t(tail);index[tail]=int16_t(src);
      if(t!=old){
        const int dst=head[t]+rng.below(count[t]),other=cells[dst];
        --count[t];
        const int back=cells[head[t]+count[t]];
        cells[dst]=int16_t(back);index[back]=int16_t(dst);
        // One unreserved t has turned into an unreserved old.
        cells[last]=int16_t(other);index[other]=int16_t(last);++count[old];
        bag[other]=int8_t(old);bag[i]=int8_t(t);
      }
    }
  }
};
} // namespace face
