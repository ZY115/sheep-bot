// Bit-for-bit reference for the CUDA kernel, and a CPU adapter for the
// learned scorer. Checks all summary rows against paired integer contingencies.
#include "cloud_path.hpp"
#include <cstdio>
#include <memory>
#include <cstring>
#include "../joint/frontier.hpp"
namespace cloud {
inline bool score(const Board& g,int first,int trials,int* out){
    std::fill_n(out,64,0);
    for(int i=0;i<trials;i++){
        Trace trace;
        Path p(g,i>>1,i&1);
        if(!p.run(first,(i>>1)&1,trace))return false;
        for(int k=0;k<32;k++)out[k+32*(i&1)]+=trace.metric(k);
    }
    return true;
}
}
API int integer_score(const short* x,int roots,const int* actions,int arms,int trials,int* out){
    using namespace cloud;
    if(!x||!actions||!out||trials<2||trials>1024||trials%2)return -1;
    int prev=-1;Board b;
    for(int j=0;j<arms;j++){
        int i=actions[2*j];
        if(i<0||i>=roots)return -2;
        if(i!=prev){
            if(!b.load(x+Batch*i))return -3;
            prev=i;
        }
        if(!score(b,actions[2*j+1],trials,out+64*j))return j+1;
    }
    return 0;
}
