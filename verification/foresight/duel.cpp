// Compare legal actions with a common public history and an identical mentor.
// No seed, simulation IDs, physical identities or hidden cards cross this ABI.
#include "mentor.hpp"
#include "unpack.hpp"
#include <memory>
#include <string>
#ifdef DEEP_ROLLOUT
#include "branch_features.hpp"
#endif
namespace catalog {
#ifdef DEEP_ROLLOUT
constexpr int WidthInput=descriptions::Wide,Stride=80;
static thread_local std::unique_ptr<Supplement> posterior;
static thread_local int paths=0;
#else
constexpr int WidthInput=recovery::Descriptor,Stride=80;
#endif
static thread_local std::unique_ptr<recovery::Mentor> model;
}
#include "voting.hpp"

namespace catalog {
using namespace recovery;
#ifdef DEEP_ROLLOUT
inline void packet(const descriptions::Expand& d,int a,int worlds,int flags,float* x){
    d.features(a,worlds,paths,x);
}
#else
inline void packet(const Details& d,int a,int worlds,int flags,float* x){
    std::copy_n(d.context,Shared,x);
    d.features(a,worlds,x+Shared);
    if(flags&1)std::copy_n(voters.front()->mean+256,64,x+256);
    if(flags&2)std::copy_n(voters.front()->mean+242,4,x+242);
}
#endif
} // namespace catalog

#ifdef DEEP_ROLLOUT
API int distribution(const float* v,int len,int paths){
    try{
        if(!v||len<=0||paths<0||paths>128)return 0;
        catalog::posterior=std::make_unique<Supplement>();
        catalog::posterior->load(v,len);
        catalog::paths=paths;
        return 1;
    }catch(...){catalog::posterior.reset();return 0;}
}
#endif

API int mentor_start(){
    try{
        catalog::model=std::make_unique<recovery::Mentor>();
        catalog::model->load();
        return 1;
    }catch(...){catalog::model.reset();return 0;}
}

API int examine(const int16_t* state,int length,const int16_t* past,int num,int last,int first,int gate,
                int worlds,int flags,float* output,int rows){
    using namespace catalog;
    if(voters.empty()||!state||!output||!model||rows<1||worlds<0||worlds>128)return -1;
    try{
        Position p;
        Seen s;
        if(!p.load(state,length)||!unpack(state,length,past,num,last,s))return -1;
        if(!p.eligible(first)||(gate&&p.e.depth>=gate))return 0;
        auto o=model->rank(s);
#ifdef DEEP_ROLLOUT
        if(!posterior)return -1;
        descriptions::Expand descr(s,p,o,*posterior,state);
#else
        Details descr(s,p,o);
#endif
        float ref[WidthInput];packet(descr,first,worlds,flags,ref);
        int n=0;
        p.each([&](int a){
            check(n<rows,"duel output size");
            float* y=output+Stride*n++;
            float x[WidthInput];
            if(a==first)std::copy_n(ref,WidthInput,x);
            else packet(descr,a,worlds,flags,x);
            y[0]=a;y[1]=recovery::index(o,a);
            describe(p.e,y+2);
            auto action=x+Shared;
            std::copy_n(action,8,y+10);
            y[18]=action[13];y[19]=action[54];y[20]=action[19];
            y[21]=action[32];y[22]=action[33];y[23]=action[59];
            score(x,ref,y+24);
            for(int j=0;j<32;j++)y[44+j]=.5f*(action[160+j]+action[192+j]);
            y[76]=action[99];y[77]=action[107];y[78]=probability(o,a);y[79]=o.begin;
        });
        return n;
    }catch(...){return -2;}
}
