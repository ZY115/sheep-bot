// Cheap training diagnostic on synthetic shapes. Geometry is supplied to Sim,
// so this is NOT the blind benchmark. No results here count as actual wins.
#define main train_generator_entry
#include "duels.cpp"
#undef main
#include <iomanip>

namespace {
int greedy(const Level& l,const Net& policy,int head) {
  State start=fresh(l);look(l,start);
  Sim s(l.b,Policy::tuned());
  s.load(start,std::vector<int8_t>(l.type.begin(),l.type.end()));s.kinds=l.types;
  Eye eye(&policy,l.b,l.types);
  while(!s.done()){
    int ids[MAXN],n=0;
    Eye::legal(s,s.kinds,[&](int i){ids[n++]=i;});
    if(!n)break;
    int best=0;
    if(n>1){
      eye.look(s);
      float z=-1e20;
      for(int i=0;i<n;i++){
        float y[4];eye.value(s,ids[i],y);
        const float score=head==3?y[0]+.25f*y[1]+.12f*y[2]:y[head];
        if(score>z)best=i,z=score;
      }
    }
    if(!s.dryStep(ids[best]))std::abort();
  }
  return s.d.left;
}
}
#ifndef ACTOR_FUNCTIONS_ONLY
int main(int argc,char**argv){
  if(argc<7){std::cerr<<"actors new-file.csv games seed jobs head model1.bin [...]\n";return 2;}
  const int count=std::stoi(argv[2]),jobs=std::stoi(argv[4]),head=std::stoi(argv[5]);
  const uint64_t seed=std::stoull(argv[3]);
  if(count<=0||head<0||head>3||jobs<1||jobs>32||std::filesystem::exists(argv[1]))return 3;
  std::vector<std::unique_ptr<Net>> models;
  for(int i=6;i<argc;++i){
    auto model=std::make_unique<Net>();
    if(!model->load(argv[i]))return 4;
    models.push_back(std::move(model));
  }
  std::vector<std::vector<int>> data(count);
  auto start=std::chrono::steady_clock::now();
  share(jobs,count,[&](int i){
    Rng r(seed+i);
    auto l=trainingBoard(r);
    data[i]={l.b.n,l.types};
    for(auto& m:models)data[i].push_back(greedy(l,*m,head));
  });
  std::ofstream out(argv[1]);
  out<<"id,n,kinds";for(size_t j=0;j<models.size();++j)out<<",left"<<j;out<<"\n";
  std::vector<int> w(models.size()),plus(w),minus(w),rest(w);
  for(int i=0;i<count;++i){
    out<<i;for(int q:data[i])out<<','<<q;out<<"\n";
    for(size_t j=0;j<models.size();++j){
      const int left=data[i][2+j];
      rest[j]+=left;w[j]+=left==0;
      plus[j]+=left==0&&data[i][2]>0;
      minus[j]+=left>0&&data[i][2]==0;
    }
  }
  for(size_t j=0;j<w.size();++j)
    std::cout<<argv[6+j]<<" "<<w[j]<<"/"<<count<<" +"<<plus[j]<<" -"<<minus[j]<<" avg left "<<double(rest[j])/count<<"\n";
  std::cout<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"s\n";
  out.close();
  return out?0:5;
}
#endif
