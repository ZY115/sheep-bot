// Offline public packet -> action-by-action estimates, no environmental RNG.
#include "future.hpp"
#ifdef CLOUD_FEATURES
#include "cloud_cpu.cpp"
#endif
#include <memory>

namespace catalog {
using namespace foresight;
using forecast::WidthSim;
constexpr int WidthInput=Width+WidthSim,Stride=80;
 } // namespace catalog
#include "voting.hpp"

namespace catalog {
struct Forecast {
#ifdef CLOUD_FEATURES
    cloud::Board graph;
    explicit Forecast(const int16_t* state){
        check(graph.load(state),"unsupported hypothesis count");
    }
#else
    explicit Forecast(const int16_t*){}
#endif
    void pack(const Position& p,int a,int rank,int limit,float* out)const{
    p.features(a,rank,out);
    if(!limit){std::fill_n(out+Width,WidthSim,0.f);return;}
#ifdef CLOUD_FEATURES
    int result[WidthSim];
    check(cloud::score(graph,a,2*limit,result),"conditional branch failed");
    for(int j=0;j<WidthSim;j++)out[Width+j]=float(result[j])/float(limit);
#else
    forecast::Future(p).summary(a,limit,12,out+Width);
#endif
    }
};
} // namespace catalog

API int compare(const int16_t* state,int length,const int* order,int count,int first,int gate,int samples,
                float* output,int rows){
    using namespace catalog;
    if(voters.empty()||!state||!order||!output||rows<1||count<0||count>128||samples<0||samples>128)return -1;
    try{
        Position p;
        if(!p.load(state,length))return -1;
        if(!p.eligible(first)||(gate&&p.e.depth>=gate))return 0;
        auto rank=[&](int a){
            int n=int(std::find(order,order+count,a)-order);
            return n<count?n:-1;
        };
        Forecast scenarios(state);
        float reference[WidthInput];scenarios.pack(p,first,rank(first),samples,reference);
        int added=0;
        p.each([&](int a){
            check(added<rows,"action buffer");
            float x[WidthInput];int r=rank(a);
            if(first!=a)scenarios.pack(p,a,r,samples,x);
            else std::copy_n(reference,WidthInput,x);
            float* y=output+Stride*added++;
            y[0]=a;y[1]=r;
            std::copy_n(x+288,16,y+2);
            y[18]=x[309];y[19]=x[350];y[20]=x[315];y[21]=x[328];y[22]=x[329];y[23]=x[355];
            score(x,reference,y+24);
            for(int j=0;j<32;j++)y[44+j]=.5f*(x[Width+j]+x[Width+32+j]);
            y[76]=x[395];y[77]=x[403];y[78]=x[286];y[79]=x[287];
        });
        return added;
    }catch(...){return -1;}
}
