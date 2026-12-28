// Shared evaluator for paired action classifiers. Define the input width before inclusion.
#pragma once
namespace catalog {
template<int A,int B>void dense(const float* in,const float (&w)[A][B],const float (&b)[B],float* out,bool last=false){
    std::memcpy(out,b,B*sizeof(float));
    for(int i=0;i<A;i++)for(int j=0;j<B;j++)out[j]+=in[i]*w[i][j];
    if(!last)for(int j=0;j<B;j++)out[j]/=1.f+std::exp(-std::clamp(out[j],-32.f,32.f));
}

struct Parameter {
    float mean[WidthInput],scale[WidthInput];
    float w1[WidthInput][160],b1[160],w2[160][80],b2[80],w3[240][96],b3[96],w4[96][48],b4[48],w5[48][8],b5[8];
    void embed(const float* in,float* out)const{
        float v[WidthInput],h[160];
        for(int j=0;j<WidthInput;j++)v[j]=std::clamp((in[j]-mean[j])/scale[j],-10.f,10.f);
        dense(v,w1,b1,h);dense(h,w2,b2,out);
    }
    void head(const float* a,const float* b,float* y)const{
        float x[240],h[96],z[48];
        for(int i=0;i<80;i++){
            x[i]=a[i];x[80+i]=b[i];x[160+i]=std::abs(a[i]-b[i]);
        }
        dense(x,w3,b3,h);dense(h,w4,b4,z);dense(z,w5,b5,y,true);
    }
    void scores(const float* x,const float* y,float* z)const{
        float a[80],b[80],u[8],v[8];embed(x,a);embed(y,b);
        head(a,b,u);head(b,a,v);
        for(int i=0;i<8;i++){
            float m=std::max(0.f,std::max(u[i],v[i]));
            float p=std::exp(u[i]-m),q=std::exp(v[i]-m);
            float d=p+q+std::exp(-m);
            z[i]=p/d;z[i+8]=q/d;
        }
    }
};
static thread_local std::vector<std::unique_ptr<Parameter>> voters;
inline void score(const float* a,const float* b,float* pred){
    float total=0,each[16];
    std::fill_n(pred,20,0.f);
    float lo=2,hi=-2,m=0;
    for(auto& net:voters){
        net->scores(a,b,each);
        float gain=0;
        constexpr float w[8]={.62f,.16f,.12f,.04f,.03f,.02f,.01f,0.f};
        for(int j=0;j<8;j++)gain+=w[j]*(each[j]-each[j+8]);
        lo=std::min(lo,gain);hi=std::max(hi,gain);m+=gain;total+=gain*gain;
        for(int j=0;j<16;j++)pred[j]+=each[j];
    }
    float n=float(voters.size());m/=n;
    for(int j=0;j<16;j++)pred[j]/=n;
    pred[16]=m;pred[17]=std::sqrt(std::max(0.f,total/n-m*m));pred[18]=lo;pred[19]=hi;
}
 } // namespace catalog

API int append(const float* w,int n,int reset){
    using namespace catalog;
    if(!w||n!=int(sizeof(Parameter)/sizeof(float)))return -1;
    if(reset)voters.clear();
    if(voters.size()>=8)return -1;
    auto next=std::make_unique<Parameter>();std::memcpy(next.get(),w,sizeof(Parameter));
    for(float s:next->scale)if(!(s>0))return -1;
    voters.push_back(std::move(next));return int(voters.size());
}

API int paired_scores(const float* x,const float* r,int n,float* y){
    using namespace catalog;
    if(voters.empty()||!x||!r||!y||n<0||n>8192)return 0;
    for(int i=0;i<n;i++)score(x+i*WidthInput,r+i*WidthInput,y+i*20);
    return 1;
}
