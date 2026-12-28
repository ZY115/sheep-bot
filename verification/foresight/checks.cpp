// Independent, unpruned tap enumeration and tiny-shuffle combinatorics.
#include "inputs.hpp"
#include <random>
#include <iostream>
#include <sstream>
using namespace foresight;
namespace {
int brute(const Graph& g,const State& s,int depth){
    if(!depth)return 0;
    int best=0;
    for(Mask m=g.bright(s);m;){
        int i=pop(m);
        if(i==s.held||(s.n==6&&s.cnt[s.face[i]]!=2))continue;
        State q=s;g.advance(q,i);
        int hit=q.landed-s.landed;
        best=std::max(best,hit+brute(g,q,depth-hit));if(best==depth)return best;
    }
    for(int k=0;k<g.kinds;k++)if(s.spare[k]&&(s.n<6||s.cnt[k]==2)){
        State q=s;g.advance(q,-1-k);
        int hit=q.landed-s.landed;
        best=std::max(best,hit+brute(g,q,depth-hit));if(best==depth)return best;
    }
    return best;
}
double wash(const Graph& g,const State& s) {
    int n=0,lit=size(g.bright(s)&g.main);
    int mult[Types]{};
    for(Mask m=s.live;m;){
        int i=pop(m);mult[int(s.face[i])]++;
    }
    int tile[48];
    for(int t=0;t<g.kinds;t++){
        int more=(3-(mult[t]+s.cnt[t]+s.spare[t])%3)%3;
        for(int i=0;i<mult[t]+more;i++)tile[n++]=t;
    }
    int wins=0,cases=0;
    for(int set=0;set<(1<<n);set++)if(std::popcount(unsigned(set))==lit){
        int c[Types]{};for(int j=0;j<n;j++)if((set>>j)&1)c[tile[j]]++;
        bool hit=false;for(int t=0;t<g.kinds;t++)
            hit|=s.cnt[t]+s.spare[t]+c[t]>=3&&3-s.cnt[t]<=7-s.n;
        wins+=hit;cases++;
    }
    return double(wins)/cases;
}
}
int main(){
    std::mt19937 rng(229102);
    int positive=0,bags=0;
    for(int test=0;test<12000;test++){
        Graph g;State s;
        g.kinds=4+int(rng()%2);
        int slots=3+rng()%4;
        while(s.n<slots){int t=rng()%g.kinds;if(s.cnt[t]<2)s.push(t);}
        if(rng()%3==0)s.spare[rng()%g.kinds]=1;
        g.count=3+int(rng()%6);
        for(int i=0;i<g.count;i++){
            s.live|=bit(i);g.main|=bit(i);s.face[i]=rng()%g.kinds;
            for(int j=0;j<i;j++)if(!(rng()%4))g.link(j,i);
        }
        int expected=brute(g,s,3);
        auto route=exits(g,s,3,1000000);
        check(!route.capped,"cutoff");
        check(std::min(3,route.depth)==expected,"group reachability");
        positive+=expected>0;
        if(test<1200){
            Bag bag(g,s);
            for(int t=0;t<g.kinds;t++)bag.extra[t]=s.spare[t];
            auto reference=wash(g,s);
            check(std::abs(reference-bag.match(0))<1.e-9,"shuffle probability");
            bags++;
        }
    }
    std::cout<<"12000 graphs, "<<positive<<" reachable; "<<bags<<" exact shuffle checks OK\n";
}
