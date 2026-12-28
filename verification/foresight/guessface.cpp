#include "face_model.hpp"
#include "unpack.hpp"
#include <memory>
namespace draws {
static thread_local std::unique_ptr<Model> model;
}
API int connect(const float* w,int n){
    using namespace draws;
    try{
        model=std::make_unique<Model>();
        if(!w||n<1)return 0;
        model->load(w,n);
        return 1;
    }catch(...){model.reset();return 0;}
}

API int test_context(const int8_t* raw,int count,float* p){
    using namespace draws;
    if(!model||!raw||!p||count<1)return 0;
    try{
        for(int j=0;j<count;j++){
            Context q;
            std::memcpy(&q,raw+j*sizeof(Context),sizeof(Context));
            model->predict(q,p+j*Colors);
        }
        return 1;
    }catch(...){return 0;}
}

API int predict_piles(const int16_t* state,int len,const int16_t* past,int count,int last,
                      int guard,float* dest,int capacity){
    using namespace draws;
    try{
        if(!model||!state||!dest||capacity<1)return -1;
        Position q;
        Seen s;
        if(!q.load(state,len)||!unpack(state,len,past,count,last,s))return -1;
        if(s.kinds+2>Colors||s.n>5||(guard>0&&q.e.depth>=guard))return 0;
        int n=0;
        for(int j=0;j<s.count;j++){
            if(!Context::pile(s,j)||!q.eligible(j))continue;
            if(n>=capacity)return -2;
            float* u=dest+40*n++;
            Chance h;
            h.estimate(*model,s,q,j);
            u[0]=j;u[1]=q.e.depth;u[2]=q.e.visible;u[3]=q.e.capped;u[4]=h.pairs;
            u[5]=h.next;u[6]=h.uncovered;u[7]=h.irreversible;
            u[8]=h.natural;u[9]=h.open;u[10]=h.two;u[11]=h.many;u[12]=h.room;
            u[13]=h.match;u[14]=h.hit;u[15]=h.afterM;
            u[16]=q.bag[0];u[17]=q.bag[1];u[18]=q.bag[2];u[19]=q.bag[3];
            std::copy_n(h.p,Colors,u+20);
        }
        return n;
    }catch(...){return -3;}
}
