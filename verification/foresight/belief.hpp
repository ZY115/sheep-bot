// Analytic summaries of what can be inferred about the unseen multiset.
// They are priors and conditional probabilities, never observations of a shuffle.
#pragma once
#include "clearance.hpp"
namespace foresight {
struct Bag {
    int k=0,main[Types]{},other[Types]{},free[Types]{},lit=0,visible=0,total[Types]{};
    int minimum[Types]{},low=0,all=0,slot=0;
    int count[Types]{};
    Bag(const Graph& g,const State& s,int clear=-1){
        k=g.kinds;slot=s.n;
        Mask open=g.bright(s);
        for(Mask m=s.live;m;){
            int i=pop(m),t=s.face[i];
            if(bit(i)&g.main){main[t]++;visible++;lit+=!!(bit(i)&open);}
            else other[t]++;
            if(bit(i)&open)free[t]++;
        }
        for(int j=0;j<3;j++)if(s.buried[j]>=0)other[int(s.buried[j])]++;
        for(int i=0;i<k;i++){
            count[i]=s.cnt[i];
            free[i]+=s.table(i);
            other[i]+=s.table(i)+s.cnt[i];
            total[i]=main[i]+other[i]+g.cleared[i]+3*(i==clear);
            minimum[i]=(3-total[i]%3)%3;
            low+=minimum[i];
            all+=total[i];
        }
    }
    // Probability of a visible group after washing, given a proposed composition.
    // No replacement. Count all ways to miss with a polynomial for constrained colors.
    double match(int nominal)const{
        int population=0,unlimited=0;
        double a[65]{};a[0]=1;
        int top=0;
        for(int t=0;t<k;t++){
            int n=main[t]+minimum[t]+std::max(0,nominal-total[t]-minimum[t]);
            population+=n;
            int need=3-count[t];
            if(need>7-slot){unlimited+=n;continue;}
            // Only currently bright reserve cards can complete a visible group.
            const int limit=need-1-extra[t];
            if(limit<0)return 1;
            if(!limit||!n)continue;
            const int hi=std::min(lit,top+std::min(n,limit));
            for(int i=hi;i>0;i--){
                a[i]+=a[i-1]*n;
                if(i>=2&&limit>=2)a[i]+=.5*n*(n-1)*a[i-2];
            }
            top=hi;
        }
        if(!lit)return 0;
        double choose=1.,miss=0.,allWays=1.;
        for(int i=0;i<=lit;i++){
            if(lit-i<=top)miss+=choose*a[lit-i];
            if(i<lit){
                choose*=(unlimited-i)/double(i+1);
                allWays*=(population-i)/double(i+1);
            }
        }
        return allWays>0?std::clamp(1.-miss/allWays,0.,1.):0.;
    }
    int extra[Types]{};
    void describe(const Graph& g,const State& s,float* f){
        for(int t=0;t<k;t++)extra[t]=s.table(t);
        for(Mask m=g.bright(s)&~g.main;m;){int i=pop(m);++extra[int(s.face[i])];}
        f[0]=lit;f[1]=visible;f[2]=low;f[3]=std::max(0,240-all-low)/3.f;
        for(int i=0;i<k;i++){
            int t=count[i];
            if(t&&free[i]+t<3){
                f[4]+=minimum[i];
                f[5]+=std::max(0,15-total[i]);
                f[6]+=main[i];f[7]+=t;
                f[8]+=!main[i];f[9]+=t==2;
            }
            if(t==2)f[10]+=minimum[i];
            if(t&&main[i]+other[i]<3)f[11]+=t;
            f[12]+=minimum[i]==2;
            if(t==1&&free[i])f[13]+=free[i];
        }
        if(slot>=3&&(s.stock&Mix)){
            f[14]=float(match(15));f[15]=float(match(18));
        }
    }
};
} // namespace foresight
