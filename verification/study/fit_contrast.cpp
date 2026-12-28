// Direction of change conditional on discordance. Oblivious logistic
// gradient boosting. IDs select one split and a single bagging decision
// per game. They never occur in tree features or serialized comparisons.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
using namespace std;
namespace fs=std::filesystem;
namespace contrast {
constexpr int D=960,B=32,H=6;
void require(bool v){if(!v)throw runtime_error("invalid binary or arguments");}
struct Target{int game,site,rank,tap,outcome,partition;};
static_assert(sizeof(Target)==24);
using Cuts=array<float,B>;
struct Data {
  vector<Target> label;
  vector<uint8_t> bins;
  Cuts cuts[D];
  int n;
  explicit Data(fs::path src){
    n=int(fs::file_size(src/"y.bin")/sizeof(Target));
    require(n>0&&n<2000000);
    label.resize(n);bins.resize(n*D);
    auto load=[&](const char* name,void* dest,size_t bytes){
      ifstream file(src/name,ios::binary);
      require(bool(file.read(static_cast<char*>(dest),bytes))&&file.peek()==EOF);
    };
    load("y.bin",label.data(),label.size()*sizeof(Target));
    load("x.bin",bins.data(),bins.size());
    load("cuts.bin",cuts,sizeof cuts);
    for(auto& r:label){
      require(r.game>=0&&r.game<65536&&r.outcome>=0&&r.outcome<=1&&r.rank>=1&&r.rank<=3);
      require(r.partition==2||r.partition==(r.game%8==7));
    }
    for(int d=0;d<D;++d){
      int b=cuts[d][0];
      require(b>=0&&b<B);
      for(int k=1;k<b;++k)require(cuts[d][k]<cuts[d][k+1]);
      auto x=feature(d);
      for(int i=0;i<n;++i)require(x[i]<=b);
    }
  }
  const uint8_t* feature(int index)const{return bins.data()+index*n;}
};
float logit(float p){return logf(p/(1-p));}
float sigmoid(float x){return 1.f/(1.f+expf(-x));}
struct Sum {
  double g=0,h=0;
  Sum& operator+=(const Sum& b){g+=b.g;h+=b.h;return *this;}
  Sum operator-(const Sum& b)const{return {g-b.g,h-b.h};}
  double norm(double pen)const{return g*g/(h+pen);}
};
struct Train {
  const Data& table;
  int n;
  vector<float> f,weight;
  vector<int> leaf,cols;
  vector<uint8_t> bag;
  vector<Sum> delta;
  mt19937 rng;
  int bits,take,scheme,keep;
  double rate,l2;
  static constexpr int L=1<<H;
  Train(const Data& d,int depth,int requested,int weighting,int fraction,double eta,double penalty,int seed):
      table(d),n(d.n),f(n),weight(n),leaf(n),bag(65536),delta(n),rng(seed),
      bits(depth),take(requested),scheme(weighting),keep(fraction),rate(eta),l2(penalty){
    require(bits>0&&bits<=H&&take>=1&&keep>=20&&keep<=100&&rate>0&&rate<=1&&l2>=.1);
    for(int k=0;k<D;++k)if(d.cuts[k][0])cols.push_back(k);
    require(!cols.empty());
    take=min(take,int(cols.size()));
    vector<int> counts(65536);
    for(auto& s:d.label)if(!s.partition)++counts[s.game];
    double pos=0,total=0,number=0;
    for(int i=0;i<n;++i){
      auto& t=d.label[i];
      if(t.partition)continue;
      double c=counts[t.game];
      double w=scheme==2?1/c:scheme==1?1/sqrt(c):1.;
      weight[i]=float(w);pos+=w*t.outcome;total+=w;++number;
    }
    require(pos>0&&pos<total);
    fill(f.begin(),f.end(),logit(float(pos/total)));
    for(float& w:weight)w*=float(number/total);
  }
  void metrics(int step,ostream& out){
    struct Info{int n=0,ok=0,up=0,down=0;double nll=0,brier=0;};
    Info y[2];
    for(int i=0;i<n;++i){
      auto& r=table.label[i];
      if(r.partition==2)continue;
      Info& a=y[r.partition];
      ++a.n;
      double p=sigmoid(f[i]);
      a.ok+=(p>.5)==r.outcome;
      a.nll+=log1p(exp(double(f[i])*(r.outcome?-1:1)));
      a.brier+=pow(p-r.outcome,2);
      if(p>.55)(r.outcome?a.up:a.down)++;
    }
    for(int t=0;t<2;++t){
      auto& a=y[t];
      out<<step<<','<<t<<','<<a.n<<','<<a.nll/a.n<<','<<a.brier/a.n<<','<<a.ok<<','<<a.up<<','<<a.down<<'\n';
    }
    out.flush();
  }
  void tree(ostream& dest){
    for(auto& b:bag)b=rng()%100<unsigned(keep);
    fill(leaf.begin(),leaf.end(),0);
    int stop=0;
    for(int i=0;i<n;++i){
      auto& t=table.label[i];
      float w=weight[i]*bag[t.game];
      float p=sigmoid(f[i]);
      delta[i]={w*(t.outcome-p),w*p*(1-p)};
      if(w>0)stop=i+1;
    }
    shuffle(cols.begin(),cols.end(),rng);
    int width=1;
    for(int h=0;h<bits;++h){
      double best=-1;
      int feature=-1,cut=0;
      Sum sum[L]{};
      for(int i=0;i<stop;++i)sum[leaf[i]]+=delta[i];
      for(int u=0;u<take;++u){
        int d=cols[u],size=table.cuts[d][0];
        auto xs=table.feature(d);
        Sum hist[B*L]{};
        for(int i=0;i<stop;++i)hist[leaf[i]*B+xs[i]]+=delta[i];
        double score[B]{};
        for(int j=0;j<width;++j){
          Sum left;
          auto all=sum[j];
          double base=all.norm(l2);
          for(int k=0;k<size;++k){
            left+=hist[j*B+k];
            auto right=all-left;
            score[k]+=left.norm(l2)+right.norm(l2)-base;
          }
        }
        for(int k=0;k<size;++k)if(score[k]>best){
          best=score[k];feature=d;cut=k;
        }
      }
      require(feature>=0);
      auto x=table.feature(feature);
      dest<<feature<<' '<<cut<<' '<<table.cuts[feature][cut+1]<<' ';
      for(int i=0;i<n;++i)leaf[i]+=width*(x[i]>cut);
      width*=2;
    }
    Sum sums[L]{};
    float applied[L];
    for(int i=0;i<stop;++i)sums[leaf[i]]+=delta[i];
    for(int j=0;j<width;++j){
      auto q=sums[j];
      applied[j]=float(rate*clamp(q.g/(q.h+l2),-1.5,1.5));
      dest<<applied[j]<<' ';
    }
    dest<<'\n';
    for(int i=0;i<n;++i)f[i]+=applied[leaf[i]];
  }
};
}
int main(int argc,char** argv){
  using namespace contrast;
  if(argc!=11){cerr<<"source output rounds depth cols scheme bag-percent eta penalty seed\n";return 1;}
  fs::path dest=argv[2];
  Data x(argv[1]);
  int ticks=stoi(argv[3]);
  Train learner(x,stoi(argv[4]),stoi(argv[5]),stoi(argv[6]),stoi(argv[7]),stod(argv[8]),stod(argv[9]),stoi(argv[10]));
  require(ticks>0&&ticks<=3000&&fs::create_directories(dest));
  ofstream description(dest/"params.txt"),data(dest/"trees.txt"),stats(dest/"diagnostics.csv");
  for(int k=3;k<argc;++k)description<<argv[k]<<' ';
  description<<'\n';
  data<<setprecision(10)<<learner.bits<<' '<<learner.f[0]<<'\n';
  stats<<setprecision(10)<<"round,partition,n,nll,brier,correct,up55,down55\n";
  learner.metrics(0,stats);
  for(int tick=1;tick<=ticks;++tick){
    learner.tree(data);
    if(!(tick%5)||tick==ticks)learner.metrics(tick,stats);
    if(!(tick%50))cout<<tick<<" trees"<<endl;
  }
  data.close();stats.close();description.close();
  require(data&&stats&&description);
  return 0;
}
