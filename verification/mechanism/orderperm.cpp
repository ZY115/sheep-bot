// Permutation reference distribution of the maximum two-way Pearson statistic.
// Only anonymous histogram counts and a rational threshold enter this program.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
using W = __int128_t;
using U = uint64_t;
int main(){
    int k,edge,m0,reps;
    U seed,s0;
    while(cin>>seed>>reps>>k>>edge>>m0>>s0){
        assert(0<k&&k<=64&&edge>=1&&m0>=edge&&reps>=0);
        U den=1;
        array<int,64> total{};
        array<U,64> step{};
        vector<int> deck;
        for(int i=0;i<k;i++){
            int size;cin>>size;
            assert(size>=1&&size<=320);
            total[i]=size;
            deck.insert(deck.end(),size,i);
            W q=W(den/gcd(den,U(size)))*size;
            assert(q<(W(1)<<54));
            den=U(q);
        }
        int n=int(deck.size());
        assert(n<=320&&m0<=n-edge&&s0<=den*U(n));
        for(int j=0;j<k;j++)step[j]=den/total[j];
        // Pearson = (n*sum_i c_i^2/K_i - m^2) * n / (m*(n-m)).
        // A tie is counted. Precompute the integer threshold at every cut.
        array<U,321> bound{};
        W ref=W(n)*s0-W(m0)*m0*den;
        W divisor=W(n)*m0*(n-m0);
        assert(ref>=0);
        for(int m=edge;m<=n-edge;m++){
            W threshold=ref*m*(n-m)+W(m0)*(n-m0)*m*m*den;
            bound[m]=U((threshold+divisor-1)/divisor);
        }
        auto extreme=[&](){
            array<int,64> seen{};
            U score=0;
            for(int m=1;m<=n-edge;m++){
                int a=deck[m-1];
                score+=step[a]*(1+2*seen[a]++);
                if(m>=edge&&score>=bound[m])return true;
            }
            return false;
        };
        mt19937_64 rng(seed);
        int ge=0,count=0;
        if(reps){
            for(int j=0;j<reps;j++){
                shuffle(deck.begin(),deck.end(),rng);
                ge+=extreme();count++;
            }
        }else{
            assert(n<=11);
            do{ge+=extreme();count++;}while(next_permutation(deck.begin(),deck.end()));
        }
        cout<<ge<<' '<<count<<'\n';
    }
}
