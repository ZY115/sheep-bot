// Compare the coefficient algorithm against literal subsets of cards.
// A separate large-shape test compares the neutral model to a falling-
// factorial posterior and renames every label in the nonneutral mixture.
#include "gpu/cohort.hpp"
#include <bit>
#include <iostream>
#include <map>
#include <random>
#include <vector>

using namespace cohort;

static void need(bool ok){if(!ok)throw std::logic_error("cohort test");}
static void equal(double a,double b){
  if(!(std::abs(a-b)<1.e-9*std::max(.000001,std::max(std::abs(a),std::abs(b))))){
    std::cerr<<a<<" versus "<<b<<"\n";need(false);
  }
}

static long long assignments=0,rows=0,labels=0;
static void exact(int k,int g,int mode){
  const int n=3*g;
  std::vector<std::map<Counts,Weights>> truth(n);
  std::vector<double> normal(n);
  for(int extra=0;extra<(1<<k);++extra){
    if(std::popcount(unsigned(extra))!=g%k)continue;
    std::vector<int> tile;
    for(int t=0;t<k;++t){
      int total=3*(g/k+((extra>>t)&1));
      for(int h=0;h<total;++h)tile.push_back(t);
    }
    need(int(tile.size())==n);
    for(int m=1;m<(1<<n);++m){
      int h=std::popcount(unsigned(m));
      Counts z{};
      for(int j=0;j<n;++j)if((m>>j)&1)++z[tile[j]];
      double w=1;
      for(int j=0;j<n;j+=3){
        int bits=(m>>j)&7;
        if(bits!=0&&bits!=7)w*=factors[mode];
      }
      normal[h-1]+=w;
      for(int t=0;t<k;++t)if(z[t]){
        --z[t];
        truth[h-1][z][t]+=w*(z[t]+1.)/h;
        ++z[t];
      }
      ++assignments;
    }
  }
  for(int h=0;h<n;++h){
    double all=0.;
    for(auto& [x,w]:truth[h]){
      Estimate e;
      need(e.fit(x,k,g,g,mode));
      double sum=0.;
      for(int t=0;t<k;++t){
        equal(w[t]/normal[h],e.joint[t]);
        sum+=e.joint[t];
        ++labels;
      }
      equal(e.mass,sum);all+=sum;
      ++rows;
    }
    equal(all,1.);
  }
}

int main(int argc,char**argv){
  if(argc!=2)return 1;
  for(int k=2;k<=4;k++)for(int g=1;g<=5;g++)
    for(int w=0;w<Models;++w)exact(k,g,w);
  std::cout<<"weighted selections "<<assignments<<", histories "<<rows<<", joint checks "<<labels<<std::endl;
  std::mt19937 random(171634273);
  long long comparisons=0;
  int trials=std::stoi(argv[1]);
  need(trials>0);
  for(int j=0;j<trials;++j){
    int k=10+random()%10,g=73+random()%23,n=g*3;
    std::vector<int> bag;
    for(int t=0;t<g;++t)bag.insert(bag.end(),3,t%k);
    std::shuffle(bag.begin(),bag.end(),random);
    int h=random()%n;
    Counts x{},y{};
    for(int t=0;t<h;++t)++x[bag[t]];
    inventory::Posterior neutral;
    Prediction a,b;
    need(neutral.calculate(x,k,73,95)&&a.fit(x,k));
    int offset=1+random()%(k-1);
    for(int i=0;i<k;++i)y[(i+offset)%k]=x[i];
    need(b.fit(y,k));
    equal(a.odds,b.odds);
    double sum=0.;
    for(int i=0;i<k;++i){
      equal(a.base[i],neutral.next[i]);
      equal(a.mixture[i],b.mixture[(i+offset)%k]);
      equal(a.clustered[i],b.clustered[(i+offset)%k]);
      ++comparisons;
      sum+=a.mixture[i];
    }
    equal(sum,1.);
  }
  Counts excess{};excess[0]=22;
  Prediction p;
  need(!p.fit(excess));
  std::cout<<trials<<" real-size histories, "<<comparisons<<" forecast and permutation checks"<<std::endl;
}
