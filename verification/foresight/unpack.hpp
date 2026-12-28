#pragma once
#include "observe.hpp"
namespace foresight {
inline bool unpack(const int16_t* data,int len,const int16_t* past,int count,int last,Seen& s,int limit=56){
    if(len<10||!past||count<0||count>Max||last>=count||last< -1)return false;
    s.count=data[0];s.kinds=data[1];s.past=data[2];s.n=data[3];s.stock=data[4];s.mixed=data[5];s.held=data[6];
    if(s.past!=count||s.count<0||s.count>limit||limit>Max||s.kinds<1||s.kinds>Types||s.n<0||s.n>6)return false;
    if(len!=10+s.n+2*s.kinds+6*s.count)return false;
    s.last=last;
    int p=10;
    for(int i=0;i<s.n;i++)s.bar[i]=data[p++];
    for(int k=0;k<s.kinds;k++)s.cleared[k]=data[p++];
    for(int k=0;k<s.kinds;k++)s.out[k]=data[p++];
    for(int i=0;i<s.count;i++,p+=6){
        auto u=data+p;s.tiles[i]={u[0],u[1],u[2],u[3],u[4],u[5]};
    }
    for(int i=0;i<count;i++){
        const int16_t* u=past+4*i;
        if(u[3]<-1||u[3]>=s.kinds)return false;
        s.history[i]={u[0],u[1],u[2],u[3]};
    }
    return true;
}
} // namespace foresight
