// Independent stress panels. Six deals share geometry, pattern totals and
// the noisy triplet stream. Only the assignment to positions changes.
// Never linked with the player.
#include "levels.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <tuple>

namespace pressure {
using namespace sheep;
namespace fs=std::filesystem;
using Vec=std::vector<int>;
template<class T>void shuffle(std::vector<T>& v,Rng& r){
  for(int j=int(v.size());j>1;--j)std::swap(v[j-1],v[r.below(j)]);
}
Level shape(Rng& random,int mode){
  if(mode>=3)return makeShape(random,15,mode==3?modern:classic);
  if(mode==1)return makeShape(random,15,daily);
  for(int attempt=0;attempt<512;++attempt){
    Builder b;
    daily(b,random);
    auto original=std::move(b.ps);
    b.ps.clear();
    int offset=mode==0?-6:6;
    // The bottom two levels of daily() alternate. Drop/add three cycles
    // without shifting either of the two peripheral stacks.
    for(auto p:original){
      if(p.y>48){b.one(p.x,p.y,p.z);continue;}
      if(p.z+offset>0)b.one(p.x,p.y,p.z+offset);
      if(offset>0&&p.z<=2)for(int k=0;k<offset;k+=2)b.one(p.x,p.y,p.z+k);
    }
    while(b.ps.size()%3)b.ps.erase(b.ps.begin()+random.below(int(b.ps.size())));
    if(int(b.ps.size())-6*offset<219||int(b.ps.size())-6*offset>285)continue;
    Level l;l.b.pos=std::move(b.ps);l.b.build();return l;
  }
  throw std::runtime_error("shape cap");
}
Vec arrange(const Vec& labels,const Vec& order){
  Vec result(labels.size(),-1);
  for(int j=0;j<int(order.size());++j)result[order[j]]=labels[j];
  if(std::count(result.begin(),result.end(),-1))throw std::logic_error("permutation");
  return result;
}
void panel(fs::path folder,std::ostream& table,uint64_t seed,int panel,int mode,double noise){
  Rng r(seed);
  auto level=shape(r,mode);
  const auto& b=level.b;
  const int n=b.n;
  // First-order controls. The layout and its file order stay fixed.
  Vec colors(15),groups;
  std::iota(colors.begin(),colors.end(),0);shuffle(colors,r);
  for(int i=0;i<n/3;++i)groups.push_back(colors[i%15]);
  shuffle(groups,r);
  std::vector<std::pair<double,int>> keyed;
  for(int i=0;i<n;++i){
    double z=std::sqrt(-2*std::log(r.real()+1e-12))*std::cos(6.283185307179586*r.real());
    keyed.emplace_back(i+noise*z,i);
  }
  std::sort(keyed.begin(),keyed.end());
  Vec stream;
  for(auto [key,i]:keyed)stream.push_back(groups[i/3]);
  Vec base(n),near;
  std::iota(base.begin(),base.end(),0);
  auto by=[&](int i){
    auto p=b.pos[i];
    return std::tuple(-b.height[i],p.y,(p.y/4)%2?56-p.x:p.x,i);
  };
  std::sort(base.begin(),base.end(),[&](int a,int c){return by(a)<by(c);});
  std::map<int,Vec,std::greater<int>> strata;
  for(int i:base)strata[b.height[i]].push_back(i);
  Vec within,mirror;
  for(auto [h,row]:strata){
    shuffle(row,r);
    within.insert(within.end(),row.begin(),row.end());
    auto folded=[&](int i){
      auto p=b.pos[i];
      return std::tuple(p.y,std::abs(p.x-28),p.x,i);
    };
    std::sort(row.begin(),row.end(),[&](int a,int c){return folded(a)<folded(c);});
    mirror.insert(mirror.end(),row.begin(),row.end());
  }
  // Take a disjoint random sample of swaps across 1..3 adjacent heights.
  Vec across=within;
  Vec permutation(n);std::iota(permutation.begin(),permutation.end(),0);shuffle(permutation,r);
  Vec taken(n);
  for(int i:permutation)if(!taken[i]){
    Vec other;
    for(int j=0;j<n;++j)if(!taken[j]){
      int d=std::abs(b.height[within[i]]-b.height[within[j]]);
      if(d>=1&&d<=3)other.push_back(j);
    }
    if(!other.empty()){
      int j=other[r.below(int(other.size()))];
      std::swap(across[i],across[j]);taken[i]=taken[j]=1;
    }
  }
  // Mixed spatial/vertical walk sensitivity. No hidden solution is enforced.
  auto remaining=base;
  while(!remaining.empty()){
    int a=near.empty()?base.front():near.back();
    auto distance=[&](int i){
      auto p=b.pos[i],q=b.pos[a];
      int dx=p.x-q.x,dy=p.y-q.y,dz=b.height[i]-b.height[a];
      return std::tuple(dx*dx+dy*dy+25*dz*dz-20*b.height[i],by(i));
    };
    auto it=std::min_element(remaining.begin(),remaining.end(),
                             [&](int i,int j){return distance(i)<distance(j);});
    near.push_back(*it);remaining.erase(it);
  }
  Vec any=base;shuffle(any,r);
  std::vector<std::pair<std::string,Vec>> orders={{"ordered",base},{"within",within},
       {"across",across},{"mirror",mirror},{"local",near},{"random",any}};
  auto fixed=arrange(stream,base);
  int swaps=std::accumulate(taken.begin(),taken.end(),0)/2;
  if(swaps<n/6)throw std::logic_error("too few changes");
  for(int k=0;k<int(orders.size());++k){
    auto& [style,order]=orders[k];
    Vec label=arrange(stream,order);
    int moved=0,withinRow=0,changed=0;
    for(auto& [h,row]:strata){
      std::array<int,15> diff{};
      for(int i:row){++diff[fixed[i]];--diff[label[i]];changed+=label[i]!=fixed[i];}
      for(int x:diff)moved+=std::max(0,x);
      for(size_t j=1;j<row.size();++j)withinRow+=label[row[j-1]]==label[row[j]];
    }
    if((k==0||k==1||k==3)&&moved)throw std::logic_error("layer histogram");
    const int id=int(orders.size())*panel+k;
    std::ofstream f(folder/(std::to_string(id)+".txt"),std::ios::binary);
    for(int i=0;i<n;++i){
      auto p=b.pos[i];f<<p.x<<' '<<p.y<<' '<<p.z<<' '<<label[i]<<'\n';
    }
    f.close();
    if(!f)throw std::runtime_error("file");
    table<<id<<','<<style<<','<<seed<<','<<n<<','<<panel<<','<<mode<<','<<noise<<','
         <<strata.begin()->first<<','<<changed<<','<<moved<<','<<withinRow<<'\n';
  }
}
}
int main(int argc,char** argv){
  using namespace pressure;
  if(argc!=4){std::cerr<<"new_directory panels seed\n";return 1;}
  fs::path folder=argv[1];
  const int count=std::stoi(argv[2]);
  const uint64_t start=std::stoull(argv[3]);
  if(count<=0||count%20||!fs::create_directories(folder))return 2;
  std::ofstream info(folder/"panels.csv",std::ios::binary);
  info<<"case,group,seed,n,panel,shape,noise,peak,different,layer_distance,row_pairs\n";
  constexpr double scales[]={.75,2.75,7.5,14.0};
  for(int i=0;i<count;++i)panel(folder,info,start+i,i,i%5,scales[i/5%4]);
  info.close();
  return !info;
}
